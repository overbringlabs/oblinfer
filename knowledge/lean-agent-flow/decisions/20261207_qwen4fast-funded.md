---
id: D-20261207-11
date: 2026-12-07
status: standing
areas: [qwen4, gpu, serving]
source: Isaak 2026-12-07 — "fund C2 as PR-5f, fold the rest into the open PRs" on R-20261207-05.
---

# qwen4_fast copyables: C2 funded as PR-5f, C1/C3/C4/C5/C6 folded

Ruling:

- **PR-5f (funded, new)**: jmeans-MXFP6 exact-argmax lm_head for qwen4 — Cauchy-Schwarz bound
  prunes the low-precision scan (MXFP6 e2m3, ~400 MB extra resident), ~22 exact-BF16 survivors
  make the argmax bit-identical to the brute BF16 scan. Port source: chenwainuo/qwen4_fast
  `csrc/kernels_tc.cuh` §16 + `kernels_w15.cuh` (Apache-2.0, attribution headers kept).
- **Folded into open PRs** (no new slices): C1 per-plane FP8/MXFP quality budget -> PR-5e rows
  (qwen4-mtp already landed increment 1 `0a58940` — the budget table is their ablation prior:
  GR/HC FP8 safe 0.00%; GDN/QSA proj safe at MXFP6; shared expert NOT per-row FP8, keep BF16 or
  block-32 MXFP8; MoE FP16-TC dequant beats BF16 accumulate). C3 wave-fit grids + STACK:0 audit ->
  all PR-5c-ii kernel work. C4 TC QSA scorer / head-major KV / select early-out -> PR-5c-ii depth
  rows. C5 `expert_profile_q4ep.bin` hit-mass EP split -> PR-5e tooling. C6 df_vocab 32768 + TC
  split-KV draft-context attention + commit-on-aux overlap -> PR-5d rows.

Consequences recorded at ruling time:

1. **PR-5f vs the offline-dense-fp8 path is a fork, not a stack.** qwen4-mtp measured only
   2.4/3.3 GiB free after load (plan note 2026-12-07) — an offline checkpoint that *replaces*
   BF16 dense with e4m3 would delete the exact BF16 lm_head table that PR-5f's survivor pass
   re-scores against. If that path is funded later, PR-5f is superseded for serving (FP8 lm_head
   then rides the replacement table; their kernel-test KL 1.4e-11 says quality is fine — argmax
   flips are the open question the ids anchor would catch). Until then PR-5f stands: it is the
   anchor-exact B=1 lever that needs no checkpoint conversion and no dtype surgery in
   placement/uploader.
2. Ordering: PR-5f kernels + gates touch only NEW qwen4-local files (`kernels/head/`). The
   decoder.cu/mtp.cu call-site hooks (`QWEN4_LM_JMEANS=1`) wait until qwen4-mtp releases
   decoder.cu — board + plan carry the coordination; the flag stays default-OFF (byte-identical
   tree, house rule).
3. Reopen trigger for C2 rejection: a measured B=1 step-time win < 4% at gate, or survivor counts
   overflowing the SMEM budget on 45-SM turbo cards (their numbers are 170-SM 5090).
