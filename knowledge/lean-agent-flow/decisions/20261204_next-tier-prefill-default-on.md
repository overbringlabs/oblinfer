---
id: D-20261204-01
date: 2026-12-04
status: standing
areas: [inkling, gpu, serving, gates]
question: Ship the native sm_120a FP8-dense + NVFP4-MoE prefill paths as the serving default?
---

# Next-tier prefill kernels: default ON

Ruling (self, under D-20261129-01 delegation; gate method per L-20261204-01): the native Blackwell prefill
paths ship default ON on both dual-16 GB profiles and the single-card profile alike. Opt out with
`INGINE_PREFILL_FP8_DENSE=0` / `INGINE_PREFILL_NVFP4_MOE=0` (BF16 dequant paths stay in-tree).

## Why

- Gain: +36.3% prefill over the Wave-1 BF16 peak @32k on 2× RTX 5070 Ti (5,746 → 7,833 tok/s; +78.4% over
  the original 4,390), +32.8% @8k on 2× RTX 5060 Ti (2,726 → 3,621); 250k prompt in 49.9 s. The NVFP4 hop
  also shrinks the cross-card `xm` wire 3.55× (1.57 vs 5.56 MB/chunk), which is the scarce resource
  without P2P.
- Quality: multi-slice real-model gate — combined PPL −1.01% (better, not worse), mean KL 3.21e-2 against
  a reference spread of 8e-2, 96.7% top-1 / 99.9% top-5, DSpark acceptance identical (1.87 @32k / 3.12
  @8k). compute-sanitizer: 0 errors on the default path incl. LoopCD.
- No decode-kernel numerics changed; decode-path bit locks untouched.

## Consequences

- Docs and the model card now quote the FP8+NVFP4 rows as "measured" (README, `hf/README.md`); the BF16
  rows exist only behind the env opt-out.
- Future prefill levers (chunk-size retune, FP8 for T<64 tails, EP verify under graphs) baseline against
  7,833/3,621, not the BF16 numbers.
- Reopen condition: any quality-gate regression on a new pack shape re-arms the opt-out debate; keep the
  gate binary wired into CTest so the next flip re-uses it.
