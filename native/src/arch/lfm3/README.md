# lfm3 — LiquidAI LFM3-1.7B (Lfm3ForCausalLM), GGUF-first multi-quant pack

Single-card dense hybrid: 24 layers = 13 shortconv + 6 full attention + 5 sliding-window (256)
attention, hidden 2048, head_dim 128, 16Q/4KV, SwiGLU FFN 7680, sandwich norms, tied 128k vocab,
262144 ctx. Weights arrive as GGUF (Q8_0 and the mixed NVFP4 repack); no HF-safetensors path.

Status (2026-12-02, plan `knowledge/lean-agent-flow/plans/20261202_lfm3-pack.md`):
- DONE: constants + GGUF tensor-name grammar + inventory check; core GGUF reader; plane-splitting
  loader (Q8 file 1.8 s); `q8_gemv` + shared `nvfp4_gemv` on split planes; fused shortconv (7-tap,
  shift-left state); attention `norm_rope_store` + `attn_decode` (warp-per-head, gated epilogue).
  Gates: `model_lfm3_{names,data_check,gemv,shortconv,attn}` all PASS incl. real-file chains <=5e-7.
- DONE (step 7): eager decoder + llama.cpp greedy-ids gate — q8 short 64/64 EXACT, q8 32k
  soft-pass (ordering near-tie), nvfp4 report-only. Numerics replicate llama's q8_1-activation
  GEMV and the factor-division rope (both pinned from llama.cpp source, see README notes in
  kernels/quant/q8_gemv.h and kernels/attn/attn.h).
- NOT YET: CUDA-graph decode + bench + KV-dtype decision (8).

Quant policy (D-20261202-02): Q8_0 is the serving default — the NVFP4 repack costs +4.6 % PPL at
W4A16 vs Q8 (plan step-0 rows); the NVFP4 path stays compilable and runnable for experiments. The
repack's FFN-only fp4 grammar (`.scale` + `.input_scale` triples) is understood; `input_scale` is
loaded but ignored — the engine's decode is W4A16 GEMV, never their W4A4.

Bench anchors (this box, 5060 Ti): llama.cpp 51ab45e3c NVFP4 tg 223.9 / Q8_0 tg 154.7; engine
targets: Q8 >= 180-215, NVFP4 >= 250-290 tg.
