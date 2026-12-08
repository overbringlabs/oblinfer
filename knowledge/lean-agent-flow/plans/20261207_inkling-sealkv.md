---
id: P-20261207-05
date: 2026-12-07
status: active
areas: [inkling, serving, gpu, capacity, quality]
source: D-20261207-09 (Isaak funds the seal wave, seal4 first, inkling first) on R-20261207-04.
---

# Inkling SealKV (seal4-first) — implementation plan

Design truth: arXiv 2612.02036 (CC-BY) + this repo's verified notes in
`reviews/20261207_seppia-basinkv-port-study.md` §3/§5/§5.5. seppia (`~/github/seppia`) is a
read-only design map (BUSL-1.1): constants from the paper, code from scratch, no transcription.

Frame (D-20261207-09): ship `seal4` (K4V4) behind a flag, codec built b-parameterized
(b_K,b_V ∈ {2,3,4}) so seal2/3/42 are later instantiations. fp8 default untouched; the default
flip is a separate ruling after the battery.

## Steps

| # | step | write-set | deps | status |
|---|---|---|---|---|
| S1 | seal area: format header (constants, region geometry, boundary math host+device, block record layout, `Spec` byte calc), codebook (fp16 patterns + values from the paper's construction, independently derived and property-verified), FP32/FP64 host reference codec (rotate, pairwise-tree mean, INT4 record, tail-biting Viterbi via padded forward-window DP to a proven fixed point), tests host half | `native/src/arch/inkling/kernels/seal/{seal.h,seal_kernels.h,seal_kernels.cu,seal_ref.h,CMakeLists.txt}`, `native/CMakeLists.txt` (+seal area), `native/tests/kernels/test_seal.cpp` + CMake | — | **DONE** — `kernels_seal` PASS via ctest (this host); eff-bits 3.72/2.70/1.82 (paper 3.79/–/–), block rel-rms 4.7%, codebook 127-distinct/std 2.000764/±6.75 all asserted |
| S2 | device codec kernels: `seal_pack_block` (16-token block -> codes+scales+aux from ring rows), `seal_step` (one position per step, batched over visits x sides x heads, device-pos, graph-clean), `seal_lut_fill`, fwht128 device helpers — same tests' CUDA halves green | same as S1 | S1 | **DONE** — `291538dabf` + gate GREEN on supra sm_120 (`/tmp/seal-gate.log`): device pack BIT-IDENTICAL to reference (0 bad bytes), idempotent, seal_step silent off-boundary / exact on-boundary; `kernels_seal PASS` RC=0 |
| S3 | attn integration: State allocation (blocks/aux/sink/ring beside k_full; heads-split 4+4 unchanged), prefill pack path (write ring BF16-rotated + pack completed blocks), `attn.cu` seal decode arm (LutMode 1 for M<=2 = 64 KiB packed-pair, mode 0 fallback; sink/ring BF16 direct; nb_seal_far rel-skip; one online softmax; M=1..8) | `native/src/arch/inkling/model/{state.cpp,runtime.cpp,runtime.h,decoder.cpp,prefill.cpp,model_data.h,generator.cpp}`, `native/src/arch/inkling/kernels/attn/{attn.cu,attn.h}` | S2 | **partial** — S3a 64f3b7c8 (regions+flag), b0 7b9fdc6158 (counter trigger + boundary truth, L-20261208-02), b1 55093c070a (decode mirror+step, both devices), b2 baaeab03c9 (prefill mirror + scratch pack + ctr), S3c-1/2 (this commit): RAW-RING ruling + read arm (resolver M=1/M>1, decode helpers, KS=1 pin, per-device tables) - all gated on supra sm_120. REMAINING: S3c-3 k_full shrink + prefill-attention resolver + store guard (the capacity win), S3d CLI + park/restore. The LutMode-1 packed-pair table is NOT needed for correctness (direct decode per row, gated bit-exact); it stays a perf lever for S5. |
| S4 | gates battery: codec self-consistency + MSE-vs-FP64 (eff-bits >= 3.7 Gaussian @b=4) + idempotence; model: PPL/KL envelope vs fp8 reference (bar: seal4 <= today's next-tier-prefill gate class, |dPPL| <= 1.5%, meanKL <= 3.2e-2, top1 >= 96.5%), ids anchors re-baselined (tolerance regime, first-divergence recorded), spec-violation count vs BF16 (bar 0 at m<=8), EP 4+4 bit-identical vs single-card, graph replay with growing pos, park/restore byte-exact | `native/tests/model/test_inkling_seal_quality.cpp` (+ CMake), gate scripts in supra/turbo `/tmp/…` (tree files only) | S3 + GPU window | pending |
| S5 | capacity rows + docs: 262k/512k/1M boot+tg/pp rows both hosts vs fp8, `--kv seal4` in README env table + runtime-manifest note, PROGRESS | `README.md`, `native/src/arch/inkling/README.md`, ledgers | S4 | pending |

GPU windows: per-run flock (`/tmp/supra-gpu.lock` / `/tmp/turbo-gpu.lock`), never held across
turns; llama-swap seats outrank; qwen4-mtp is WAITING on turbo's seat — S2/S4 supra first.

Reroute rule: an attn.cu/state.cpp write claimed by another agent -> take S1/S2 (new-area files
only) steps further; circle back.

## Status notes

- 2026-12-08 S3c-1 RULING (RAW-RING) + LANDED: the ring stores PLAIN BF16 (seppia stores it
  pre-rotated; we do not). Rotation is codec-internal: pack rotates in-register (rotate_src,
  byte-identity gated both ways), decode unrotates in-register. Consequence: sink, ring, and
  decoded sealed rows all reach attention as TRUE-FRAME bf16 rows, so the read arm is a row
  RESOLVER over the existing bf16 machinery - the frame split (Rq variant, per-block q.mu SIMT
  dots, split V accumulators + final FWHT) is NOT needed and the softmax loop stays untouched.
  Landed with this ruling: seal_unrotate_warp4/halfwarp8 (seal_rotate.cuh, transcribing
  seal_ref::unrotate_row), seal_decode.cuh (row decode: window bits -> C1024 __ldg -> *a ->
  unrotate -> + m*(u-8) -> bf16; half-warp 16x8 = the M=1 mapping, warp 32x4 = the tile mapping),
  kCptc1024_dev global fp32 table (upload_codebook) + cptc1024_dev(), seal_decode_test launcher,
  mirror kernel + attn.cu store simplified to raw copies, seal_step rotate_src=true. Gates:
  decode == host mirror bit-identical + round-trip rel-rms < 0.08 + all S2/b2 gates re-green on
  supra (raw ring is now the storage truth).
  S3c-2 SURFACE (next): in attn.cu FULL bf16 path (F8=false instantiations - the bf16 tile
  machinery already exists), a per-key resolver: pos < kSink -> seal_sink row; kSink <= pos <
  seal_boundary(p0) -> decode (seal_decode_row_halfwarp in the M=1 load path, seal_decode_row_warp
  in the M>1 tile loader writing the swizzled smem rows); pos >= boundary -> seal_ring slot.
  Params gains the code/aux/cptc pointers + boundary is a device constexpr of p0. k_full/v_full
  shrink to zero rows when seal is on (S3a deferred it; sites: state.cpp alloc, runtime.cpp
  full_rows_bytes/save/restore (S3d), DecodeArgs::cache_rows at decoder.cpp/prefill.cpp ->
  sink+ring geometry instead). rel-bias, softmax, mma, epilogue: untouched.
- 2026-12-07: plan opened, S1 started (this session).
- 2026-12-07 S1 CLOSED on both ISAs: kernels_seal PASS locally (host halves) AND on supra
  (sm_120a, device halves executed: codebook constant read-back == host, geometry mirror ==
  header). Mirror lives at supra `~/work/ob-seal/native` (rsync'd trees, CUDA 13.3, reconfigure
  needs `CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` in non-login shells).
- 2026-12-07 S1 verified: kernels_seal PASS - fixed point reached b=4 24/24, b=3 24/24, b=2 23/24
  (oscillation filed T-20261207-13, does not affect seal4); eff-bits 3.72/2.70/1.82; block rel-rms
  4.7%. encode_row returns a NEGATIVE cost to signal non-convergence - the device-vs-reference
  diff (S2) reads it. A latent self-assignment UB in the test's ratio math died in the same pass.
- 2026-12-08 S3b-b0 (pre-integration design fix, L-20261208-02): the exact-match `seal_step`
  trigger can SKIP boundaries at verify widths 1..8 (frontier bounces) - replaced by
  per-(head, side) counters sealing `[ctr, sealed_blocks_at(pos + step_m))` (State.seal_ctr,
  zeroed by reset_state); and `seal_boundary` (stage-kTail) disagreed with `block_sealable`
  (kDelta) for every non-stage N - one truth now: boundary = kSink + floor((N-kDelta-kSink)/16)*16,
  geometry sweep extended to every N with a maximality assertion. Gates: kernels_seal PASS on
  supra sm_120 (counter scenarios incl. bounce/recovery/m=8, bit-identity kept); aux pad
  bytes 132..143 are don't-care (neither writer touches them - comparator fixed).
- 2026-12-07 S2 design pass (first skeleton attempt reverted - it was placeholder CUDA and got
  deleted before it could reach the tree; the findings it forced are what matters):
  * A BIT-level DP (state = last L-1 bits, 1024 states) is WRONG for a warp: the owner-lane mapping
    degenerates (32 destinations onto 2 lanes) and parent/traceback needs ~66 KB of smem per row.
  * The paper's Eq. (13) gives the right shape: window w_d is a function of THREE consecutive
    symbols -> a SYMBOL-step BACKWARD DP with state = the next L-b bits: 64 states (b=4), 16
    branches, search history 128x64x6bit = ~6 KB shared per row - warp-friendly, matches the
    paper's "codebook in registers, search history in shared memory" statement.
  * Determinism contract: host DP costs are DOUBLE today; the device will do fp32 costs. S2 must
    either pack the reference costs as fp32 (seal_ref, ORACLE flags) or gate bit-identity per
    boundary-tie tolerance. Decide during the first supra compile-run, do not guess.
  * Dev loop: no sm_120 here (workstation is sm_89, cubin won't run) - S2 iterate happens on supra
    via the ob-seal mirror tree, per-run flock /tmp/supra-gpu.lock; measured: the lock CAN be held
    23+ min by other agents' windows (one queue timeout at -w 1400), so gate runs go in the lock
    as a single short `-c` command with a long `-w`, never poll.

## S2-spec (settled 2026-12-07; the device kernel is a transcription, not a design)

Reference = contract. The host `encode_row` (seal_ref.h, this commit) is now the EXACT per-init
enumeration over the reduced symbol trellis, and `row_residual` was rewritten to normative
lane/butterfly add orders the warp reproduces 1:1. Host gates re-greened: eff-bits b4 3.7946
(paper 3.79 - the enumeration closes every cycle), b3 2.758, b2 1.865, tail/body < 2 all b,
block rel-rms 4.32%. This also resolves T-20261207-13 for the reference (no iteration, no
oscillation, any b).

Device kernel (supra iteration):
- Grid `(nblk, heads, 2 sides)`, 8 warps/block = 16 rows (2 per warp); block = one (block, head,
  side). `seal_step` = same kernel, STEP variant: grid `(1, heads, 2)`, early-exit unless
  `(((*pos_dev) - kDelta - kSink) % kBlock) == 0 && (*pos_dev) - kDelta - kSink >= kBlock`,
  sealing `bi = (pos - kDelta - kSink)/kBlock - 1` — one block per 16 steps, fixed launch shape,
  device-pos only (graph-safe).
- smem/block: 4 KB shared C1024-fp32 table (filled from `kCptcTab64_dev` doubles, sign rule per
  seal_ref::codebook1024), then 8 x warp arena: dp/ndp 2xNS f32 + par u8[T*NS] (NS=64,T=128 = 8 KB)
  + z 128xf32 + 16 word-u32 = ~9.2 KB -> total ~78 KB dynamic, `__launch_bounds__(256, 1)`;
  occupancy 1 block/SM is fine (pack/step are latency-light, once per 16 tokens).
- Per-row: read ring uint2 (4 bf16 dims 4l..4l+3) -> mu tree ((r0+r1+r2+r3 per quarter, quarters
  pair-summed, *0.0625, all __fadd_rn) -> warp amax (order-free) -> m bf16(__fdiv_rn(am,7)),
  rintf ties-even u, muhat __fmul_rn; aux: side==0 nibbles rec[0..64), side==1 rec[64..128),
  m at rec[128 + 2*side], byte j = u[2j] | u[2j+1]<<4, lane l writes rec[side*64 + 2l], [2l+1].
- encode: for init 0..NS-1: full DP (dp[init]=0 rest 1e30; d=127..0; v = lane+32*i ascending;
  k=0..BR-1 ascending; u = (v>>BB) | (k<<FB); w = sigma + BR*u; diff __fadd_rn(z,-Cf[w]);
  c __fmaf_rn; strict <; syncwarp between steps) -> closed G[init]; remember best_init (strict <,
  ascending = smallest-on-tie, matching host); ONE re-run from best_init storing par; traceback
  on lane 0 chaining v -> par[d*NS+v], sigma = v&15 into LE u32 words, lane l stores words.
  z per row: d0..d3 = __fadd_rn(xr, -muhat); ebar = butterfly(sum4seq); ss = fma chain d0..d3
  then butterfly (EXACT seal_ref order); rho sqrtf(__fmul_rn(s,1/128)) floor; a bf16(__fdiv_rn
  (rho,2)); zrow[i] = r_f16(__fmul_rn(e_i, __fdiv_rn(2,rho))); scale u16 a at obase+kBlock*CR+2t.
- Ops discipline: explicit __fadd_rn/__fmul_rn/__fmaf_rn everywhere (never trust -use_fast_math
  or FMA contraction); compile this file with the pack's default flags and BIT-ASSERT vs host.
- Cost model: per row ~ (NS+1) passes x 128 steps x ~34 lane-instr = ~283k warp-instr; prefill
  262k = 4.2 M rows -> ~2 s extra (+4 % TTFT - within the paper's 1.24-1.27x envelope); decode
  seal_step ~ 8 us/step avg (16 rows/16 steps) = <0.2 % tg - not a rate risk. b=2 later: NS=256
  passes = x4 -> +8 % prefill, revisit if the seal2 rung is funded.
- Tests to extend (test_seal.cpp device half, sm_120 only): synthetic ring [256][heads][128] bf16
  (host-rotated via seal_ref::rotate_row + bf16 round, model-like mu/sigma/spike rows) ->
  seal_pack_blocks -> memcmp k/v code arrays + aux records vs reference seal_side per (blk,side,
  head); re-pack after overwrite = bit-identical (idempotence); seal_step fires only on the
  boundary step and writes exactly the pack bytes for that bi; determinism across two launches.
