# qwen35moe session handoff — 2026-12-03 (superseding 20261130_qwen35moe-handoff.md)

Goal (owner, 2026-12-03): surpass llama.cpp on **pp AND tg, at depth, on both boxes** (supra
2x5070 Ti PCIe5 x8/x8 no-P2P; turbo 2x5060 Ti, actual negotiated links x4+x8 — measured, not assumed).
Nothing pushed this session; all work on `main`, ahead ~95.

## Scoreboard vs llama.cpp @251k, supra (depth-matched; from 59109a3 + 07bb746 + chunk retest)

| axis | llama | ours best-known | verdict |
|---|---|---|---|
| pp spec-loaded (their serving config) | 3,131 | **3,264** (layer+fp8+chunk512) | **+4%** ahead |
| pp plain | 4,039 | 3,264 | **−19%** behind |
| tg prose | 89.9 (their MTP gains 0.996x, alpha 0.416) | 103-111 raw | **+14-23%** ahead |
| tg code | 130.8 (alpha 0.796, 1.448x) | 103 raw; 121-137 spec-k3..5 projected | parity-to-ahead, UNPROVEN |

pp @32k ours (layer+fp8+chunk512): **8,391 tok/s**. Decode unchanged by both flags (172.6 @32k,
103.3 @258k). turbo: DARK — Qwen3.6-NVFP4 weights are NOT on this box (/DATA/llm/huggingface/hub
has no snapshot); owner must mount or greenlight staging. Turbo ep baselines from the old plan
(1,946 pp / 112 tg) predate layer+fp8+chunk work entirely.

## Shipped this session (verified gates; commits unpushed)

1. **`1df05ff`** layer-split prefill faults: init device-leak (band loop), span-vs-ep expert tables
   (+16-aligned stride_span), five card-0 singletons (fused/batch selection, logits/argmax per-span,
   GDN rollback span-aware, embedding reseed). Lesson L-20261201-01.
2. **`6298e1f`** 3b decode nondeterminism = legacy-stream aliasing; private per-card streams used
   consistently (`layer_streams_`, reseed re-asserts `s_`). Lesson L-20261201-02. Layer ids == ep
   bitwise: `1879 314 3377 13 271 71093 3237 198` (this is THE acceptance string for all gates).
3. **`28ec6e5`/`90d8f23`** step 4: chunk_trunk wired for layer mode (bridge, per-card chunk state,
   csplit off, span-keyed stages). Lesson L-20261201-03 (collapsed-role pair is state; partial
   migration worse than none).
4. **`1b59c49`** my own 3b-era regression: `acts_[0]` nullptr in ep anchor save (ep never calls
   alloc_span_acts). mtp_accept green again. Control-design rule in defect file item 1.
5. **`2d3dce3`** lever-exec ships: case-3 dispatch (verify step −16.6% @258k), verify-pair grid on x
   (−1.5..−4.8% at depth, ids bitwise), test links + step_batch cost-loop truth.
6. **`d5e51b5`** row-0 race root-caused+fixed: lazy `f32()` view H2D rode legacy while consumers ran
   on non-blocking streams → first-use zeros (identity-gate symptom). `stream_write()` + init
   drain. Proof: witness 8 races->0, 110 fast trials, 12x258k soak clean. Lesson L-20261203-02.
7. **`ffebebc`/`07bb746`** P5a: e4m3 dense mma = 2.00x probe rate, 1.82-1.87x isolated, **+7.1% pp
   @32k / +3.9% @258k**, default-OFF `QWEN35MOE_PREFILL_FP8MMA=1`; 16-byte dense-slot alignment
   (kills the fault class permanently); FP64 oracle 143 checks green on the new 5e-2 rung.
8. **`9ad97b9`** ruling D-20261203-01 (owner): spec ids gate = tolerance-based; flip-distance +
   flip-rate are tracked metrics; margin breaks still FAIL. Industry check: all engines ship this.
9. Ledgers: lever map (executed table), llama pp-race audit R-20261203-01 (c678f53), defect queue,
   k-sweep numbers (124bd72 E'-print; sweeps at gen=256).

## Owner decisions pending (each unblocks money)

1. **Ship chunk-512 default**: raise `kPrefillRows`/`kPrefillChunk` 256->512 + capacity re-gate.
   Measured: +16.1% pp @258k alone, +27.6% @32k stacked with fp8, ids PASS identical (retest logs
   ~/keep/chunk512/). Needs owner OK (serving-profile change; 1024 is kernel-capped out).
2. **Promote fp8 dense or keep flag off** (quality rung 2.7e-2 oracle margin, one known margin trip;
   D-20261203-01 covers ties but this rung is bigger than rounding noise — explicit call wanted).
3. **Serve flip to layer mode** on supra (adopted-pending-1+2; the flip table is in the audit file).
4. **turbo weights**: mount/stage the NVFP4 snapshot path on this box — the entire second front
   (worst pp, x4 link, layer mode's design-target) is unmeasured until then.

## Next work, ranked (all unblocked items assumed 1-3 go)

1. **Attn port (audit item A)** — pre-dequantize q8 K/V to f16 scratch + Q-in-registers + nstages=2
   cp.async pipelining into `kernels/attn/prefill_flash.cu` (their config table:
   `~/build/llama.cpp/ggml/src/ggml-cuda/fattn-mma-f16.cuh:39-52`, `fattn.cu:810-830`). This combo
   is NOT covered by the six falsified variants. Target: the 62 ms/block stage; gate: FP64 oracle
   (prefill_attn test, 2e-3 f16-class bound since no precision change), ids bitwise at 4096/16384,
   chunk parity, decode row, pp at 32k+258k, >=3 runs (4% spread). Expect the remaining pp delta
   toward their plain 4,039 to live here.
2. **tg code-parity proof** — spec k=3-5 at real acceptance vs the 130.8 bar; harness gap:
   SPEC_PROMPT ignores SPEC_DEPTHS and no ids-file input exists in test_qwen35moe_mtp_accept.cpp —
   small harness feature first (anchor bins in ~/keep/qwen35moe-sweep/). Then adaptive-starvation
   fix (alpha_hat prior; spec collapses to plain on prose warmup, reviews file has detail).
3. **Router fusion** (audit item C, −10% of MoE stage; topk-moe.cu with_norm/norm_bias pattern).
4. **turbo campaign** (after weights): ep vs layer vs fp8 vs chunk-512 matrix at 32k/258k; x4 link
   may change layer-mode bridge economics; llama bars on record: 3,768 pp / 113.7 tg @32k.
5. Spec/MTP in layer mode (step 5) + known-gaps file todo/20261201_qwen35moe-layer-mode-remaining
   (packed-export arena gap fails clean; graphs refuse layer).

## Repro / env (proven this session)

- supra build tree: `/home/tisaak/work/ob-lay/native` (configured; CUDA 13.3 nvcc; arch 120a).
  rsync edited files, `cmake --build build -j10 --target <t>`. HEAD there == repo HEAD for
  qwen35moe paths (verify md5 on first run).
- GPU: EVERY command wrapped `/tmp/gpu-run.sh <cmd>` (per-invocation flock; NEVER around loops;
  never kill owner llama-server). Other agents (qwen38, lfm3, nemotron) share this FIFO.
- Model env: `QWEN35MOE_SNAPSHOT=/DATA/llm/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/1355db6a052410cfd62085d94b58866fd0f2c3c5`
  `QWEN35MOE_CTK=q8_0 QWEN35MOE_CT_V=q8_0 QWEN35MOE_PREFILL_FP4=0 [QWEN35MOE_SPLIT_MODE=layer]`.
- Key gates: `model_qwen35moe_decoder` (ids above + determinism), `model_qwen35moe_step_batch`
  (n=1 byte-identical, worst ~3e-7), `model_qwen35moe_mtp_accept`, `model_qwen35moe_bench`
  (chunk parity 4096/16384; PREFILL=both|token|batch, DEPTHS, GEN, PREFILL_CHUNK-adjacent knobs),
  placement/capacity/upload, `kernels_qwen35moe_batch|batch_chain|prefill_gemm|prefill_attn`.
- Instruments: `QWEN35MOE_LAYERDBG` (pointer-ownership lines via pdev()), `..._HASH` (logits/head-
  input/stage hashes), `..._DUMP`/`DUMP_STATE` (per-layer/mid-iteration residual files), `..._DRAIN`
  (per-card step-entry syncs), `..._SKIP_ATTN/SKIP_MOE`, `..._BUSYCHECK`, `..._F32PROOF` (witness),
  `..._ROWDIAG`, bench `..._CHUNK_PROF` (refused in layer mode — extend if needed there).

## Pitfalls (each paid for)

- `git status` dirt is NOT the collision signal; read IN_FLIGHT. Ledger commits by other agents
  sweep shared files — read before editing (happened 4x).
- Supra `/tmp` is ephemeral — bank logs to ~/keep immediately (sweep logs lost once).
- Probe instrumentation adds syncs and MASKS stream races (armed 0/8 vs blind 2/31 — twice).
  Instrument with non-ordering tools (witness queries, F32PROOF pattern) or accept masking.
- Control experiments must revert EVERY file the error label touches (the "pre-existing" mislabel
  of my own anchor regression). Depth-matched comparisons only (the 1.88x pp claim was 131k-vs-251k).
- Flags must be value-parsed (`=0` means OFF) — presence-based reads fake green A/Bs (agent
  self-caught one).
- Harness coercion: numeric tool args can arrive as strings; avoid timeout_ms fields in some paths.
- llama's headline tg bars are spec-on and acceptance-shaped: 137.4 did NOT reproduce on real
  prompts (prose 89.9 = 0.996x); quote the truth table, not the legacy plan numbers.

## Ledger map

plans/20261130_qwen35moe-handoff.md (superseded by this file for next actions) ·
plans/20261129_plan-to-beat-llamacpp.md · reviews/20261201_qwen35moe-pp-tg-lever-map.md (executed) ·
reviews/20261203_llama-pp-race-audit.md (next-work basis) · todo/20261202_lever-exec-open-defects.md
(items 2,3 closed; 1 closed d5e51b5; remaining: 4-bench-calibration + new items above) ·
decisions D-20261203-01 (spec tolerance gate), D-20261130-01 (MMA experimental) · lessons
L-20261201-01/02/03, L-20261203-01/02 · banked artifacts: ~/keep/{qwen35moe-sweep,defectclose,
llama-real-spec,chunk512}/.
