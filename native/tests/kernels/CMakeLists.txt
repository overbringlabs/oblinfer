# Decode kernel tests against FP64 host oracles (synthetic weights at the model's shapes, < 1 GB of GPU memory).
oblinfer_add_test(NAME kernels_dense SOURCES test_dense.cpp LIBS oblinfer_kernels_dense GPU ORACLE TIMEOUT 600)
oblinfer_add_test(NAME kernels_moe SOURCES test_moe.cpp LIBS oblinfer_kernels_moe GPU ORACLE TIMEOUT 600)
oblinfer_add_test(NAME kernels_attn SOURCES test_attn.cpp LIBS oblinfer_kernels_attn GPU ORACLE TIMEOUT 900)
oblinfer_add_test(NAME kernels_head SOURCES test_head.cpp LIBS oblinfer_kernels_head GPU ORACLE TIMEOUT 600)

# SealKV codec reference (P-20261207-05 S1): FP64/FP32 host gates run everywhere; the constant-
# memory codebook and geometry mirror are compared only on an sm_120 device (S2 extends this file
# with the device codec halves).
if(TARGET oblinfer_kernels_seal)
  oblinfer_add_test(NAME kernels_seal SOURCES test_seal.cpp
    LIBS oblinfer_kernels_seal CUDA::cudart ORACLE TIMEOUT 300)
endif()
# every output bit of the M-wide weight-streaming and sliding-attention kernels (~1 GB of GPU memory)
oblinfer_add_test(NAME kernels_bitlock SOURCES test_bitlock.cpp
  LIBS oblinfer_kernels_dense oblinfer_kernels_moe oblinfer_kernels_attn GPU TIMEOUT 600)

# qwen38 GDN decode step: the FP64 reference runs everywhere (no GPU label, so ctest -LE gpu runs it); the
# CUDA comparison inside skips until an sm_120 device runs the sm_120a build.
oblinfer_add_test(NAME kernels_gdn SOURCES test_gdn.cpp LIBS oblinfer_kernels_gdn CUDA::cudart ORACLE TIMEOUT 300)
# conv1d + SiLU and the gated RMSNorm around the delta rule: FP64 halves run everywhere, the CUDA comparison
# skips off sm_120
oblinfer_add_test(NAME kernels_gdn_conv SOURCES test_gdn_conv.cpp LIBS oblinfer_kernels_gdn CUDA::cudart ORACLE TIMEOUT 300)

# Qwen3.6-35B-A3B decode attention (head 256, 2 KV heads, BF16 cache) against the FP64 reference; the CUDA
# comparison runs only on sm_120.
if(TARGET qwen35moe_attn)
  oblinfer_add_test(NAME kernels_qwen35moe_attn SOURCES test_qwen35moe_attn.cpp
                  LIBS qwen35moe_attn CUDA::cudart ORACLE TIMEOUT 300)
endif()

# q/k RMSNorm + partial rotary and the output gate of the Qwen3.6-35B-A3B attention layers
if(TARGET qwen35moe_attn)
  oblinfer_add_test(NAME kernels_qwen35moe_rope_norm SOURCES test_qwen35moe_rope_norm.cpp
                  LIBS qwen35moe_attn CUDA::cudart ORACLE TIMEOUT 300)
endif()

# The decode fusion of split_q_gate + qk_norm_rope: bitwise (memcmp) against the two-launch sequence it
# replaces, plus an FP64 anchor. Synthetic buffers, no snapshot.
if(TARGET qwen35moe_attn)
  oblinfer_add_test(NAME kernels_qwen35moe_rope_gated SOURCES test_qwen35moe_rope_gated.cpp
                  LIBS qwen35moe_attn CUDA::cudart ORACLE TIMEOUT 300)
endif()

# FP8 e4m3 and NVFP4 e2m1 decode GEMV against byte-identical CPU references
if(TARGET oblinfer_kernels_quant)
  oblinfer_add_test(NAME kernels_quant_gemv SOURCES test_quant_gemv.cpp
                  LIBS oblinfer_kernels_quant CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Qwen3.6-35B-A3B router: 256 bf16 logits, top 8, softmax over the selected logits
if(TARGET qwen35moe_moe)
  oblinfer_add_test(NAME kernels_qwen35moe_router SOURCES test_qwen35moe_router.cpp
                  LIBS qwen35moe_moe oblinfer_kernels_quant CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Qwen3.6-35B-A3B routed-expert math: silu(gate x) * (up x), summed with the router weights
if(TARGET qwen35moe_moe)
  oblinfer_add_test(NAME kernels_qwen35moe_moe SOURCES test_qwen35moe_moe.cpp
                  LIBS qwen35moe_moe oblinfer_kernels_quant CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Qwen3.6-35B-A3B token-major fused experts: one launch per projection over the eight selected experts,
# with the router ids and weights read on the device
if(TARGET qwen35moe_moe)
  oblinfer_add_test(NAME kernels_qwen35moe_fused_experts SOURCES test_qwen35moe_fused_experts.cpp
                  LIBS qwen35moe_moe oblinfer_kernels_quant CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Qwen3.6-35B-A3B shared expert: sigmoid(shared_expert_gate x) * down(silu(gate x) * up x)
if(TARGET qwen35moe_moe)
  oblinfer_add_test(NAME kernels_qwen35moe_shared_expert SOURCES test_qwen35moe_shared_expert.cpp
                  LIBS qwen35moe_moe oblinfer_kernels_quant CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Unquantized dense ops: bf16 GEMV, RMSNorm, embedding lookup
if(TARGET oblinfer_kernels_dense_ops)
  oblinfer_add_test(NAME kernels_dense_ops SOURCES test_dense_ops.cpp
                  LIBS oblinfer_kernels_dense_ops CUDA::cudart ORACLE TIMEOUT 300)
endif()

# GEMV design bench (variants side by side, realised GB/s). Run manually on sm_120.
if(TARGET oblinfer_kernels_quant)
  oblinfer_add_test(NAME bench_gemv SOURCES bench_gemv.cu LIBS CUDA::cudart TIMEOUT 600)
endif()

# Fused-experts bench (shipped kernels vs the previous launch shapes, all-local and half-remote routing).
# Run manually on sm_120a; exits with code 77 on any other device.
if(TARGET qwen35moe_moe)
  oblinfer_add_test(NAME bench_fused_experts SOURCES bench_fused_experts.cu
                  LIBS qwen35moe_moe oblinfer_kernels_quant CUDA::cudart TIMEOUT 600)
endif()

# Split (flash-decoding) attention of the Qwen3.6-35B-A3B pack: sixteen dims per lane, two position streams per
# warp, against the FP64 reference over real q8_0 and bf16 cache bytes. The CUDA comparison runs only on sm_120.
if(TARGET qwen35moe_attn)
  oblinfer_add_test(NAME kernels_qwen35moe_attn_wide SOURCES test_qwen35moe_attn_wide.cu
                  LIBS qwen35moe_attn CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Grouped FP8 GEMV: bitwise (memcmp) against the same projections run as separate fp8_gemv_batch calls, plus an
# FP64 anchor. Synthetic bytes, no snapshot; exits 77 rather than skipping green off sm_120.
if(TARGET qwen35moe_batch)
  oblinfer_add_test(NAME kernels_qwen35moe_gemv_group SOURCES test_qwen35moe_gemv_group.cpp
                  LIBS qwen35moe_batch oblinfer_kernels_quant CUDA::cudart GPU ORACLE TIMEOUT 600)
endif()

# Verify-width batch kernels: n = 1 against the shipped single-token paths, n = 2..4 against FP64 oracles.
# Synthetic bytes at the checkpoint's shapes, so it needs no model load; runs only on sm_120.
if(TARGET qwen35moe_batch)
  oblinfer_add_test(NAME kernels_qwen35moe_batch SOURCES test_qwen35moe_batch.cpp
                  LIBS qwen35moe_batch qwen35moe_moe qwen35moe_attn oblinfer_kernels_quant
                       oblinfer_kernels_gdn oblinfer_kernels_dense_ops CUDA::cudart ORACLE TIMEOUT 600)
  # The same kernels on the real checkpoint, plus the unique-expert histogram of a real 4-token chain and the
  # rates the verify cost model uses. One model load carries all of it; skipped without QWEN35MOE_SNAPSHOT.
  oblinfer_add_test(NAME kernels_qwen35moe_batch_chain SOURCES test_qwen35moe_batch_chain.cpp
                  LIBS qwen35moe_batch qwen35moe_moe qwen35moe_attn qwen35moe_uploader qwen35moe_capacity
                       qwen35moe_placement
                       qwen35moe_names oblinfer_core oblinfer_kernels_quant oblinfer_kernels_gdn
                       oblinfer_kernels_dense_ops CUDA::cudart ORACLE MODEL TIMEOUT 3600)
endif()

# Position-band KV across the two cards: the band plan and the argument guards run everywhere, the device
# halves compare banded attention against the single-cache run (bit for bit) and the FP64 oracle on sm_120.
# The cross-card cases need two sm_120 devices and skip to the single-device shape otherwise.
if(TARGET qwen35moe_attn)
  oblinfer_add_test(NAME kernels_qwen35moe_attn_bands SOURCES test_qwen35moe_attn_bands.cu
                  LIBS qwen35moe_attn CUDA::cudart ORACLE TIMEOUT 600)
endif()

# Cross-card partial exchange bench (the tensor-parallel decision, plans/20261127_qwen36-tensor-parallel.md):
# today's TwoCardSum against the zero-copy variants, the pinned memcpy floor, and NCCL when it is installed.
# Needs two sm_120 cards; exits with code 77 otherwise. Run manually on supra.
if(TARGET qwen35moe_collective)
  oblinfer_add_test(NAME bench_exchange SOURCES bench_exchange.cu
                  LIBS qwen35moe_collective CUDA::cudart GPU TIMEOUT 600)
  find_path(BENCH_EXCHANGE_NCCL_INCLUDE nccl.h)
  find_library(BENCH_EXCHANGE_NCCL_LIBRARY nccl)
  if(BENCH_EXCHANGE_NCCL_INCLUDE AND BENCH_EXCHANGE_NCCL_LIBRARY)
    target_include_directories(bench_exchange PRIVATE ${BENCH_EXCHANGE_NCCL_INCLUDE})
    # NCCL needs one thread per rank, so the reference links the thread library as well
    target_link_libraries(bench_exchange PRIVATE ${BENCH_EXCHANGE_NCCL_LIBRARY} Threads::Threads)
    target_compile_definitions(bench_exchange PRIVATE BENCH_EXCHANGE_NCCL=1)
  endif()
endif()

# Prefill GEMM bench: shipped decode GEMV vs batched tiled-FFMA and mma-f16 over the same weight bytes (plans/20261125 tail). Run manually on sm_120a.
oblinfer_add_test(NAME bench_prefill_gemm SOURCES bench_prefill_gemm.cu
                LIBS oblinfer_kernels_quant oblinfer_kernels_dense_ops qwen35moe_prefill qwen35moe_moe
                     qwen35moe_batch CUDA::cudart GPU TIMEOUT 900)

# Prefill-width GEMM parity on the real checkpoint: dense FP8 / BF16 / NVFP4 and the grouped expert path on
# real router output at M = 1..512, against the shipped single-token kernels. Skips without QWEN35MOE_SNAPSHOT
# and off sm_120.
if(TARGET qwen35moe_prefill)
  oblinfer_add_test(NAME kernels_qwen35moe_prefill_gemm SOURCES test_qwen35moe_prefill_gemm.cpp
                  LIBS qwen35moe_prefill qwen35moe_batch qwen35moe_moe qwen35moe_attn qwen35moe_uploader
                       qwen35moe_capacity qwen35moe_placement qwen35moe_names oblinfer_core oblinfer_kernels_quant
                       oblinfer_kernels_gdn oblinfer_kernels_dense_ops CUDA::cudart ORACLE MODEL TIMEOUT 3600)
endif()

# Phase 2 for the qwen38 pack: the attention/rope copies at THIS geometry (24 query heads, 4 KV heads,
# group 6, partial rotary 64/256) against FP64 host references and closed forms — single-position and
# uniform-softmax pins, group-boundary reads, the unrotated tail, the interleaved q|gate split, the
# head-plane split rejoin (card ranges against the whole-cache reference, bitwise), and the q8_0/q4_0
# cache paths at depth. CPU oracles run everywhere; the CUDA half skips off sm_120.
oblinfer_add_test(NAME kernels_qwen38_attn SOURCES test_qwen38_attn.cpp
                LIBS qwen38_attn CUDA::cudart ORACLE TIMEOUT 600)

# Chunked causal attention for prefill (kernels/attn/prefill_flash.*): n = 1..512 query rows against one cache,
# against FP64, against the shipped single-token path, and along the causal staircase; the two-card case is the
# KV-head split. `--bench` times a chunk against the shipped per-8-row path. Runs only on sm_120.
if(TARGET qwen35moe_prefill_attn)
  oblinfer_add_test(NAME kernels_qwen35moe_prefill_attn SOURCES test_qwen35moe_prefill_attn.cpp
                  LIBS qwen35moe_prefill_attn qwen35moe_batch qwen35moe_attn oblinfer_kernels_quant
                       CUDA::cudart ORACLE TIMEOUT 900)
endif()

# Phase 4-B(i): the batched GDN port (staged scan, conv roll, gates, gated norm) against the single-row
# kernels the Phase 2 oracle already pinned. One sm_120 card, no snapshot.
oblinfer_add_test(NAME kernels_qwen38_batch_gdn SOURCES test_qwen38_batch_gdn.cpp
                LIBS qwen38_batch oblinfer_kernels_quant oblinfer_kernels_gdn CUDA::cudart GPU TIMEOUT 300)

# The prefill chunk scan (gdn_recurrent_chunk, v_heads=48 — the Shape27 instantiation) BITWISE against
# the step chain the decode path runs: identical inputs, out and final state byte-identical, the ragged
# 8x8+3 tail and the 32+32+3 chained-scan boundary included. One card.
oblinfer_add_test(NAME kernels_qwen38_gdn_chunk_bits SOURCES test_qwen38_gdn_chunk_bits.cpp
                LIBS qwen38_batch oblinfer_kernels_quant oblinfer_kernels_gdn CUDA::cudart GPU TIMEOUT 300)

# GDN head-split parity (plans/20261202_gdn-head-split.md): every card-24 form BITWISE against the
# full-48 kernel's head blocks — eager step, verify scan (snapshots), chunk scan, gather mapping,
# conv (incl. csnaps stride), gated norm — plus the v_heads==24 CPU-oracle guards. One card.
oblinfer_add_test(NAME kernels_qwen38_gdn_split SOURCES test_qwen38_gdn_split.cpp
                LIBS qwen38_batch oblinfer_kernels_quant oblinfer_kernels_gdn CUDA::cudart GPU TIMEOUT 300)

# Phase 4 tail: the qwen38 NVFP4 decode GEMV variants against the shared quant GEMV. V2 (constant-LUT
# decode) and V4 (same decode, read-only tables) must be bitwise-equal row for row, V3 may differ by
# rounding only; the same run prints the GB/s table against the shared nvfp4 kernel and the shared fp8
# kernel, once over matched weight bytes and once over matched columns.
oblinfer_add_test(NAME kernels_qwen38_nvfp4_gemv2 SOURCES test_qwen38_nvfp4_gemv2.cpp
                LIBS qwen38_nvfp4_gemv2 oblinfer_kernels_quant CUDA::cudart GPU TIMEOUT 300)

# The four-query and mma verify blocks (kernels/batch/batch_attn.cu, batch_verify4_kernel + batch_verify_mma_kernel):
# n = 3..4 in one z block, eight lanes per query (FFMA) or one KV group's 24 (head, query) rows through staged f16
# m16n8k16 tiles (tensor core), so a cache row is fetched once for the whole block instead of once per query pair.
# Neither shape reduces like the single-row kernel: the four-query one groups its dots over eight lanes, the mma
# one carries f16 operands, so both gates are numeric: an fp64 oracle over the same cache bytes at 8192 rows
# (whole prefix) and at 262144 (a zeroed prefix, which makes the 4096-row window exact), flip risk against the pair
# shape (1e-4 FFMA, 1.5e-3 f16), the rate table across the L2 crossover, and an mma splits sweep at full depth.
# One card.
oblinfer_add_test(NAME kernels_qwen38_batch_attn4 SOURCES test_qwen38_batch_attn4.cpp
                LIBS qwen38_batch oblinfer_kernels_quant CUDA::cudart ORACLE GPU TIMEOUT 900)

# Bitwise gate for the batched GEMVs against the scalar kernels the batched paths must reproduce:
# kernels::bf16_gemv_batch vs dense::gemv_bf16, kernels::fp8_gemv_batch vs quant::fp8_gemv, n = 1..8 over
# three shapes. The verify/prefill/fill paths swap these under the same weights; an ulp between the pair
# puts ulps in every batched row (Phase-5 P1 draft parity chased exactly this). One card.
oblinfer_add_test(NAME kernels_qwen38_batch_gemv_bits SOURCES test_qwen38_batch_gemv_bits.cpp
                LIBS qwen38_batch oblinfer_kernels_dense_ops oblinfer_kernels_quant CUDA::cudart GPU TIMEOUT 600)

# Ported prefill-width GEMM vs the shipped scalar decode kernels on synthetic planes (fp32-reassociation
# bound for Ffma, fp16-operand bound for MmaF16, finite-launch sanity for Fp4Mma; NaN scale bytes
# excluded). Kernel scale, one card — the checkpoint-side Fp4Mma bound lands with the P3b driver gate.
oblinfer_add_test(NAME kernels_qwen38_prefill_gemm SOURCES test_qwen38_prefill_gemm.cpp
                LIBS qwen38_prefill qwen38_batch oblinfer_kernels_dense_ops oblinfer_kernels_quant CUDA::cudart GPU TIMEOUT 900)

# Ported flash prefill-attention (kernels/attn/prefill_flash.*): FP64-oracle parity over real cache bytes at
# n = 1..512, both impls (FFMA tiles, tensor-core mma tiles), split-K + combine, causal staircase, the three
# cache formats, and the head-split window. One card. Bounds per L-20261129-04 discipline: FFMA 1e-5,
# mma rms 1e-3 / tail 2e-2.
oblinfer_add_test(NAME kernels_qwen38_prefill_flash SOURCES test_qwen38_prefill_flash.cpp
                LIBS qwen38_attn qwen38_batch oblinfer_kernels_quant CUDA::cudart ORACLE GPU TIMEOUT 900)

# Nemotron-H Mamba-2 decode and chunked prefill against an FP64 reference; CUDA half needs sm_120.
if(TARGET nemotron_h_mamba)
  oblinfer_add_test(NAME kernels_nemotron_h_mamba SOURCES test_nemotron_h_mamba.cpp
                  LIBS nemotron_h_mamba oblinfer_kernels_quant CUDA::cudart GPU ORACLE TIMEOUT 600)
endif()

# Nemotron-H MoE router + experts against an FP64 oracle; CUDA half needs sm_120.
if(TARGET nemotron_h_moe)
  oblinfer_add_test(NAME kernels_nemotron_h_moe SOURCES test_nemotron_h_moe.cpp
                  LIBS nemotron_h_moe oblinfer_kernels_quant CUDA::cudart GPU ORACLE TIMEOUT 600)
endif()

# Nemotron-H attention against an FP64 oracle; CUDA half needs sm_120.
if(TARGET nemotron_h_attn)
  oblinfer_add_test(NAME kernels_nemotron_h_attn SOURCES test_nemotron_h_attn.cpp
                  LIBS nemotron_h_attn oblinfer_kernels_quant CUDA::cudart GPU ORACLE TIMEOUT 900)
endif()

# LFM3 prefill attention on tensor cores: m16n8k8 tf32 fragment map, and 3xTF32 (Ozaki) accuracy
# versus plain tf32. Pins the two facts the attention kernel is built on (fp16 Q/K fails the 32k
# anchor; single-pass tf32 is ~1e-2).
oblinfer_add_test(NAME kernels_lfm3_attn_tf32 SOURCES test_lfm3_attn_tf32.cu LIBS CUDA::cudart TIMEOUT 120)

# Qwen4-35B-A3B QSA decode (indexer query norm+rope, block scores, radix selection, block-sparse gated
# attend) against FP64 host oracles, the full 262k-cell radix case included. The CUDA half skips off sm_120.
if(TARGET qwen4_qsa)
  oblinfer_add_test(NAME kernels_qwen4_qsa SOURCES test_qwen4_qsa.cpp
                  LIBS qwen4_qsa CUDA::cudart ORACLE TIMEOUT 600)
endif()

# Qwen4-35B-A3B gated residual (hyper-connection) decode kernels against FP64 oracles: the rival-reading
# catalogue as oracle switches, the zero-injection-is-a-plain-add property, and the scalar fixture that
# pins the device to the fp32 activation contract. The CUDA half skips off sm_120.
if(TARGET qwen4_gr)
  oblinfer_add_test(NAME kernels_qwen4_gr SOURCES test_qwen4_gr.cpp
                  LIBS qwen4_gr CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Qwen4-35B-A3B PLE host path: FP8 dequant bit-identical against the host reference (device rows,
# host-mapped rows, subnormal/edge codes), the fused device-side hash + gather bit-identical against
# ngram_row_ids + dequant (host and device history paths, the eos-clamped h2 included), the gated
# mixer against the FP64 oracle with the rival bf16-activation switch, and the conv-state fold
# semantics. The CUDA half skips off sm_120.
if(TARGET qwen4_ple)
  oblinfer_add_test(NAME kernels_qwen4_ple SOURCES test_qwen4_ple.cpp
                  LIBS qwen4_ple qwen4_ple_store CUDA::cudart ORACLE TIMEOUT 300)
endif()

# Qwen4-35B-A3B PR-5f (D-20261207-11) jmeans-MXFP6 exact-argmax lm_head: ids bit-exact vs the
# dense::gemv_bf16+argmax reference (host transcription AND device path) at B=1/2/8, deterministic,
# tie->smaller-id, device build mirror byte-identical, bound audit <= 1.0 on every row. Off sm_120
# only the host halves run. QWEN4_LMHEAD_FULL=1 adds the 248,320-row production timing.
if(TARGET qwen4_head)
  oblinfer_add_test(NAME kernels_qwen4_lmhead SOURCES test_qwen4_lmhead.cpp
                  LIBS qwen4_head oblinfer_kernels_dense_ops oblinfer_kernels_quant CUDA::cudart
                  ORACLE TIMEOUT 600)
endif()
