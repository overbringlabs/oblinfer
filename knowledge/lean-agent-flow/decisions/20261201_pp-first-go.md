# D-20261201-02: pp route first, then batch1 default, then EP — operator GO

Decided by Isaak 2026-12-01 ("close the pp gap, it's embarrassing. Go B -> A -> C").

## Ratifies
- **B — pp route (now):** the 9.6x prefill deficit vs llama.cpp (179-184 vs 1760 tok/s @117k,
  cold, matched file). Stage budget from the re-anchor laps: mlp 46.6%, qkv 27.2%, gdn 19.7%,
  attn 6.2%. Work order inside B: (1) bf16 wire re-price on the post-gateup exchange (block
  re-pin in bytes; m3b line ~26.5% of depth row was pre-split), (2) FP4/e4m3 tile spans for
  mlp_up/mlp_down and in_qkv/qgate (bench_prefill_gemm arms already in tree; FFMA 24.5 TF vs
  mma-f16 39-48 TF ceiling, fp4-blockscaled ~= f16 on dense tiles), (3) e4m3-k32 probe, then
  output-axis re-layout (2.38x wire effect) and the dp4a integer-dot gemv probe.
- **A — batch1 default (after B):** e-k4midb1x identity already GREEN (74.59); ship requires
  QWEN38_SPEC_MARGINS run on b1xmma + P1 chain-family stats probe; eager-graph decision stands
  (eager wins).
- **C — EP, then KV-head split:** after A, unchanged scope.

## Consequences
- tg work parks at its current lead (52.47 vs 49.90 @117k); no new tg levers until B lands.
- The margin audit is a mandatory gate for every B step that touches wire dtype or reduction
  order (bf16 wire is common-mode; fp4 tile spans change it).
- Never weaken gates; headline rows re-banked after each B step that moves the stream.
- Coordination: leverexec holds the supra cards for the T6/T1a/P5a sweep; my B runs are short
  bench cycles + 117k re-prices under per-run locks, yielding between them.
