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
- DONE (step 8): CUDA-graph decode (graph == eager, bit-identical) + split-K flash-decode;
  Q8 tg 92 @depth-400 / 80 @32k, NVFP4 104/89 — depth-flat but SLOWER than llama.cpp's 155/224
  on this card (their mmvq is already ~80 % of DRAM floor at 1.7B; NVFP4 row uses the W4A4
  tensor-core path we reject on quality). Speed verdict + remaining levers (PDL, mega-step
  fusion, q8-KV) in plan step-8 findings. Serve integration parked: this pack is groundwork
  (second GGUF consumer, conventions pipeline), not a serving candidate yet.

Quant policy (D-20261202-02): Q8_0 default — NVFP4 W4A16 costs +4.6 % PPL and breaks greedy ids
at token 1 vs Q8; the NVFP4 path stays compiled for measurement only.

Bench numbers (this box, GPU0, 2026-12-02): engine Q8 92/80, NVFP4 104/89 vs llama.cpp
51ab45e3c Q8 tg 154.7, NVFP4 tg 223.9 (their profile: fa-on + q8-KV).
