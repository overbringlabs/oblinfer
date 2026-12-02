# lfm3 — LiquidAI LFM3-1.7B (Lfm3ForCausalLM), GGUF-first multi-quant pack

Single-card dense hybrid: 24 layers = 13 shortconv + 6 full attention + 5 sliding-window (256)
attention, hidden 2048, head_dim 128, 16Q/4KV, SwiGLU FFN 7680, sandwich norms, tied 128k vocab,
262144 ctx. Weights arrive as GGUF (Q8_0 and the mixed NVFP4 repack); no HF-safetensors path.

Status (2026-12-02, plan `knowledge/lean-agent-flow/plans/20261202_lfm3-pack.md`):
- DONE: constants + GGUF tensor-name grammar + whole-file inventory check (`model_lfm3_names`,
  `model_lfm3_data_check`), core GGUF reader (`src/core/gguf.{h,cpp}`).
- NOT YET: loader/placement + Q8_0/NVFP4 GEMVs (step 4), fused shortconv (5), attention kernels (6),
  decoder step + llama.cpp greedy-ids gate (7), CUDA-graph decode + bench (8).

Quant policy (D-20261202-02): Q8_0 is the serving default — the NVFP4 repack costs +4.6 % PPL at
W4A16 vs Q8 (plan step-0 rows); the NVFP4 path stays compilable and runnable for experiments. The
repack's FFN-only fp4 grammar (`.scale` + `.input_scale` triples) is understood; `input_scale` is
loaded but ignored — the engine's decode is W4A16 GEMV, never their W4A4.

Bench anchors (this box, 5060 Ti): llama.cpp 51ab45e3c NVFP4 tg 223.9 / Q8_0 tg 154.7; engine
targets: Q8 >= 180-215, NVFP4 >= 250-290 tg.
