# P-20261208-02: jmeans-MXFP6 head port wave (funded by D-20261208-03)

Goal: land the proven qwen4 exact-argmax head (PR-5f, `6bc9b38`, bit-exact 256/256 both hosts) in
the other packs, default OFF, exact against each pack's own reference head order.

## Steps

| # | Step | Write-set | Depends | Status |
|---|------|-----------|---------|--------|
| 1 | Shared-home extraction: `kernels/lmhead/` + `kernels/common/pdl.cuh`, qwen4 forwarding + alias headers, CMake INTERFACE alias, `pdl_env` gate param on the wrapper | `native/src/kernels/{lmhead,common}/*`, `arch/qwen4/kernels/{head/lmhead_jmeans.h,common/pdl.h,gr,qsa,ple,moe}` includes, `native/CMakeLists.txt`, `src/arch/qwen4/CMakeLists.txt`, `src/kernels/lmhead/CMakeLists.txt` | - | **LANDED (this commit)** - all four qwen4 chain gates green OFF+ON on supra, bit-exact lmhead intact, model+batch targets link through the alias |
| 2 | qwen35moe adoption: side-table build at init + greedy-path call behind `QWEN35MOE_LM_JMEANS` (default OFF, name confirmed by owner 2026-12-08). **Reference head is NEVER bf16** (owner, from code): unsloth export = FP8 E4M3 [V,2048] + BF16 per-ROW scale (`fp8_gemv_batch`/`quant::fp8_gemv` with row_scales - e4m3 byte -> float, fp32 accumulate, scale applied AFTER the full row sum, never per column slice); nvidia/mmangkad export = NVFP4 packed + e4m3 block scales + weight_scale_2. Side table builds from WHICHEVER form the head IS; exactness oracle = that form's own gemv. **Layer-split warning (owner): the trunk lm_head plane lives on the pipeline END span (span 1, or span 0 once byte-balance empties it) - the build must go through the placed-entry accessor (the one behind row_scales_for / build_trunk_head, which now carries a whole-plane fallback rule, byte-tested), never index planes_ directly, or the layer-split's moved head silently reads a zero plane.** | `arch/qwen35moe/model/decoder.{cu,h}` (head call site) + side-table init + NEW `tests/model/test_qwen35moe_lmhead_parity.cpp` (ids ON==OFF at depth) | 1; **qwen35moe-chunkpipe RELEASES decoder.cu claim** (mid-FIT on placement.cpp+decoder.cu as of 2026-12-08, owner says do NOT start before their board release); owner reviews the wiring diff | blocked - waiting on 856836 |
| 3 | qwen35moe gates + serving canary: ids parity ON==OFF at 105k+262k on supra AND turbo, tok/s delta row, PPL/KL battery untouched (head only swaps the argmax path, greedy ids must match bit-for-bit) | (test runs, no new files) | 2 | pending |
| 4 | inkling adoption. **4a HIDDEN parameterization LANDED `21a4d0735e`: width is runtime (LmheadMxfp6::hidden, %256==0, <=2560), chunk-local layout generalizes - 2048 gates byte-identical to PR-5f, new width2304 ctest arm (build mirror byte-exact, bound audit 0.039, preseed byte-identical, exact ids B=1/8 x2) green OFF+ON on supra.** 4b call site: exact-order re-score against INKLING's reference head (fp8 gemv - semantics with the inkling owner) + seed-id list re-derived or kept (costs survivors only). Owner status 2026-12-08: call site = `model/runtime.cpp` + `kernels/head/head.cu`, BOTH hot under the sealkv claim (S3c-3 in a crash-fix loop, S3d after); S4 battery is the queue-jumper; the two rulings (BF16 unembed copy under dense_fp8 from weights.cpp; reference gemv order + tie rule from head.cu/generator argmax) promised WITH CITATIONS right after the c-3 gate goes green - and handoff-safe: if the session ends first it lands in PROGRESS/TODO and the next inkling session owes the answer (owner's words). FP8-rows-only bound-math question stays flagged until the weights.cpp read. | 4a: `kernels/lmhead/*` + `tests/kernels/test_qwen4_lmhead.cpp`; 4b: `arch/inkling/model/runtime.cpp` + `kernels/head/head.cu` call site | 1; inkling owner ack + exactness ruling; sealkv releases runtime.cpp + head.cu | 4a **LANDED**; 4b blocked - waiting on sealkv |
| 5 | qwen38 / nemotron_h: conditional, only if a pinned anchor flips (their nvfp4 heads passed gates approximate) | - | ruling | parked |

## Gates

- Step 1: `kernels_qwen4_lmhead` bit-exact 256/256 OFF+ON + `kernels_qwen4_{gr,qsa,ple}` green OFF+ON
  (the include/alias churn must not move a byte).
- Step 2/3: the pack's own determinism battery + a new ids-parity test; the serving canary
  (flag-OFF == flag-ON hash) is the adoption proof, same shape as PR-5f's.

## Notes

- The `pdl_env` parameter on `lmhead_exact_argmax` defaults to "QWEN4_PDL" so qwen4 call sites are
  unchanged; qwen35moe passes "QWEN35MOE_PDL" (or its own gate name - decide with 856836 at step 2).
- Step 4's layout parameterization should NOT block step 2: qwen35moe is 2048 and lands first.
