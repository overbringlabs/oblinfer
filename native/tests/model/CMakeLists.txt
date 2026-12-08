oblinfer_add_test(NAME model_data SOURCES test_model_data.cpp LIBS oblinfer_core)
# the DFlash round's position contract (bonus at pos, draft i at pos + 1 + i, stop tokens never stepped); host only
oblinfer_add_test(NAME model_nemotron_h_spec_round SOURCES test_nemotron_h_spec_round.cpp
                LIBS oblinfer_core TIMEOUT 60)
# both Qwen3.6-35B-A3B export dialects map onto one set of typed tensor keys (host only)
oblinfer_add_test(NAME model_qwen35moe_names SOURCES test_qwen35moe_names.cpp LIBS qwen35moe_names TIMEOUT 120)
# RadixArk Qwen4 NVFP4: one exporter; typed keys cover GR, the QSA indexer, PLE shards and packed MTP experts (host only)
oblinfer_add_test(NAME model_qwen4_names SOURCES test_qwen4_names.cpp LIBS qwen4_names TIMEOUT 120)
# the PLE row store against a synthetic two-file checkpoint: parse, cross-file gather against an
# independent transformers-formula hash, read_shard, prewarm, and the loader's refusals (host only)
oblinfer_add_test(NAME model_qwen4_ple_store SOURCES test_qwen4_ple_store.cpp
                  LIBS qwen4_ple_store TIMEOUT 120)
# the placement planner against a synthetic live-shape inventory: EP arena arithmetic, the host PLE block
# validated + excluded, packed MTP experts, refusals, the expert-split halves, the TP layouts (host only)
oblinfer_add_test(NAME model_qwen4_placement SOURCES test_qwen4_placement.cpp
                  LIBS qwen4_placement qwen4_names TIMEOUT 120)
# the two-card collective on this pack's shapes (no checkpoint) + the real RadixArk load through the
# uploader with byte-comparisons against the files and the host PLE proof (QWEN4_SNAPSHOT; skip-loud else)
if(TARGET qwen4_uploader)
  oblinfer_add_test(NAME model_qwen4_upload SOURCES test_qwen4_upload.cpp
                    LIBS qwen4_uploader qwen4_collective qwen4_ple_store qwen4_placement qwen4_names
                         qwen4_capacity oblinfer_core CUDA::cudart GPU MODEL TIMEOUT 2400)
endif()
# the eager decode step against the real checkpoint: init resolution, 24-token greedy run, finite
# non-degenerate logits, determinism across two passes (QWEN4_SNAPSHOT + two sm_120 cards; skip else)
if(TARGET qwen4_decoder)
  oblinfer_add_test(NAME model_qwen4_decoder SOURCES test_qwen4_decoder.cpp
                    LIBS qwen4_decoder qwen4_head qwen4_moe qwen4_ple_store qwen4_qsa qwen4_gr qwen4_ple qwen4_uploader
                         qwen4_placement qwen4_names qwen4_capacity qwen4_collective
                         qwen35moe_attn qwen35moe_moe oblinfer_kernels_gdn
                         oblinfer_kernels_dense_ops oblinfer_kernels_quant oblinfer_core
                         CUDA::cudart GPU MODEL TIMEOUT 3600)
endif()
# the MTP drafter at depth: prefill + self-fed draft chain scored against the trunk's greedy continuation
# (QWEN4_SNAPSHOT + two sm_120 cards; skip else)
if(TARGET qwen4_mtp)
  oblinfer_add_test(NAME model_qwen4_spec_depth SOURCES test_qwen4_spec_depth.cpp
                    LIBS qwen4_mtp qwen4_decoder qwen4_head qwen4_moe qwen4_ple_store qwen4_qsa qwen4_gr qwen4_ple
                         qwen4_uploader qwen4_placement qwen4_names qwen4_capacity qwen4_collective
                         qwen35moe_attn qwen35moe_moe qwen35moe_mtp_kernels oblinfer_kernels_gdn
                         oblinfer_kernels_dense_ops oblinfer_kernels_quant oblinfer_core
                         CUDA::cudart GPU MODEL TIMEOUT 3600)
endif()
# dense slots and packed expert blocks from both export dialects (host only)
oblinfer_add_test(NAME model_qwen35moe_placement SOURCES test_qwen35moe_placement.cpp
                LIBS qwen35moe_placement qwen35moe_names TIMEOUT 120)
# the cache/context ladder: pure arithmetic on free-memory numbers, no GPU
oblinfer_add_test(NAME model_qwen35moe_capacity SOURCES test_qwen35moe_capacity.cpp
                LIBS qwen35moe_capacity TIMEOUT 60)
# one real layer at a time (~1.1 GB of GPU memory)
oblinfer_add_test(NAME model_layer SOURCES test_layer.cpp LIBS oblinfer_model GPU MODEL TIMEOUT 600)
# the decode runtime (graphs, verify widths, rollback, pipelined steps, device-selected verify) and the Generator's
# stop/cancel/budget exactness on a synthetic model (< 2 GB of GPU memory)
oblinfer_add_test(NAME model_runtime SOURCES test_runtime.cpp LIBS oblinfer_model GPU TIMEOUT 600)
# the KS depth gate's host rule and graph-arm fallback (D-20261204-06): the binary re-executes itself
# once per OBLINFER_ATTN_KS / OBLINFER_ATTN_KS_MIN_CTX configuration (the env is read once a process)
# and once per runtime arm mode on the synthetic model (single device, < 2 GB; no model files)
oblinfer_add_test(NAME model_ks_gate SOURCES test_ks_gate.cpp LIBS oblinfer_model GPU TIMEOUT 600)
# SealKV S3a allocation geometry (P-20261207-05): make_state sizes the seal regions per the Spec in
# seal.h and rejects invalid configs; cudaMalloc only, no kernels, < 3 GB, no model files
oblinfer_add_test(NAME model_inkling_seal_state SOURCES test_inkling_seal_state.cpp
                LIBS oblinfer_model GPU TIMEOUT 300)
# SealKV runtime gate (P-20261207-05 S3c-3/S3d): synthetic model, seal4 ON - graph==eager,
# determinism, checkpoint + park/restore round trips bit for bit, snapshot rollback under the
# kDelta guard; < 2 GB, no model files
oblinfer_add_test(NAME model_inkling_seal_runtime SOURCES test_inkling_seal_runtime.cpp
                LIBS oblinfer_model GPU TIMEOUT 900)
# the cross-process determinism canary: the binary re-executes itself with --child twice, and the parent
# compares the sha256 of the two fresh processes' greedy id streams on the synthetic model (single device,
# < 2 GB; no model files, no env pins - it runs in the default ctest set; exit 77 only without a GPU)
oblinfer_add_test(NAME model_determinism SOURCES test_process_determinism.cpp LIBS oblinfer_model GPU TIMEOUT 600)
# prompt checkpoints with speculative decoding on the full model (~22 GB of GPU memory)
oblinfer_add_test(NAME model_reuse SOURCES test_reuse.cpp LIBS oblinfer_model GPU MODEL TIMEOUT 900)
# expert residency across two devices: the split table, the shards on the second device, the same bytes as a
# plain load_layer (~16.5 GB of GPU memory across two cards; opt in with OBLINFER_RESIDENCY_TEST=1)
oblinfer_add_test(NAME model_residency SOURCES test_residency.cpp LIBS oblinfer_model GPU MODEL TIMEOUT 1200)
# DSpark over the eager two-device step: a greedy speculative generation walks the plain decode's tokens, and
# the prompt is prefilled one token per decode step (four model loads - two fresh plain generators for the
# cross-instance equality line, two fresh spec generators under the pinned OBLINFER_SEED for the spec-arm
# reproducibility line - ~16.5 GB across both cards; OBLINFER_RESIDENCY_TEST=1)
oblinfer_add_test(NAME model_ep_spec SOURCES test_ep_spec.cpp LIBS oblinfer_model GPU MODEL TIMEOUT 2700)
# LoopCD kernels (FP64 oracle) + optional real-model parity (OBLINFER_LOOPCD_MODEL_TEST=1)
oblinfer_add_test(NAME model_loopcd SOURCES test_loopcd.cpp LIBS oblinfer_model GPU TIMEOUT 600)
if(TARGET oblinfer-validate)
  set(_validate oblinfer-validate --model-dir ${OBLINFER_TEST_MODEL_DIR} --golden ${PROJECT_SOURCE_DIR}/tests/golden/model)
  add_test(NAME model_parity COMMAND ${_validate})
  # exact greedy continuations only where the goldens have no near ties (long and FP8-cache cases flip at ties)
  set(_greedy_cases --cases kv16_chat,kv16_t300 --min-top1 1)
  add_test(NAME model_parity_generate COMMAND ${_validate} --generate ${_greedy_cases})
  add_test(NAME model_parity_spec COMMAND ${_validate} --generate --spec ${_greedy_cases})
  # long greedy paths of the Generator teacher-forced through a plain width-1 runtime: plain decoding exact;
  # speculative decoding as a rate over the four FP8-cache paths (12,000 tokens): single positions move by
  # several logits between kernel widths (30,000 tokens over all golden cases: 13-14 above 0.5 logits, 3 above
  # 2, in old and new verify kernels alike), a real bug moves most tokens
  add_test(NAME model_path COMMAND ${_validate} --path 1500 --cases abl_kv8_t300)
  add_test(NAME model_path_spec COMMAND ${_validate} --path 3000 --spec --cases abl_kv8 --max-gap-rate 15)
  set_tests_properties(model_parity model_parity_generate model_parity_spec model_path model_path_spec PROPERTIES
    LABELS "gpu;model" RESOURCE_LOCK gpu TIMEOUT 3600)
endif()
# image input on the full model: colours and text of images, prompt caches with images, an image over several
# prefill chunks (~22 GB of GPU memory)
if(TARGET oblinfer_serve AND TARGET oblinfer_kernels_vision)
  oblinfer_add_test(NAME model_vision SOURCES test_vision_generate.cpp LIBS oblinfer_model oblinfer_serve
                  LABELS vision GPU MODEL TIMEOUT 900)
endif()

# End-to-end load of the real 23 GB checkpoint through the placement plan; skipped unless QWEN35MOE_SNAPSHOT is set.
# Also the tensor-parallel proofs: both split layouts on the real weights, the split matmul against the unsplit
# one, and the two-card sum eager and inside a graph.
oblinfer_add_test(NAME model_qwen35moe_upload SOURCES test_qwen35moe_upload.cpp
                LIBS qwen35moe_uploader qwen35moe_capacity qwen35moe_placement qwen35moe_names qwen35moe_collective
                     oblinfer_kernels_quant oblinfer_core CUDA::cudart
                TIMEOUT 1800)

# One-token decoder smoke test on the real checkpoint (needs QWEN35MOE_SNAPSHOT)
# OBJECT libraries do not propagate their objects, so every one the decoder calls is listed here.
oblinfer_add_test(NAME model_qwen35moe_decoder SOURCES test_qwen35moe_decoder.cpp
                LIBS qwen35moe_decoder qwen35moe_uploader qwen35moe_capacity qwen35moe_moe qwen35moe_attn qwen35moe_batch
                     qwen35moe_prefill qwen35moe_prefill_attn
                     qwen35moe_placement qwen35moe_names oblinfer_kernels_gdn oblinfer_kernels_quant
                     oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart TIMEOUT 1800)

# Depth benchmark: prefill then decode, tok/s only (QWEN35MOE_DEPTH, QWEN35MOE_GEN)
oblinfer_add_test(NAME model_qwen35moe_bench SOURCES test_qwen35moe_bench.cpp
                LIBS qwen35moe_decoder qwen35moe_uploader qwen35moe_capacity qwen35moe_moe qwen35moe_attn qwen35moe_batch
                     qwen35moe_prefill qwen35moe_prefill_attn
                     qwen35moe_placement qwen35moe_names oblinfer_kernels_gdn oblinfer_kernels_quant
                     oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart TIMEOUT 5400)

# A/B of the two routed-expert paths on real weights (needs QWEN35MOE_SNAPSHOT)
oblinfer_add_test(NAME model_qwen35moe_moe_paths SOURCES test_qwen35moe_moe_paths.cpp
                LIBS qwen35moe_moe qwen35moe_uploader qwen35moe_capacity qwen35moe_placement qwen35moe_names
                     oblinfer_kernels_quant oblinfer_core CUDA::cudart TIMEOUT 900)

# MTP draft head: the 19 real tensors, an FP64 reference of the whole block in the test, both cache formats, the
# per-stage cost at depth, and the batched chain (rows against serial drafts, cost at 1k and 262k)
# (needs QWEN35MOE_SNAPSHOT; ~3 GB of GPU memory on the first card)
oblinfer_add_test(NAME model_qwen35moe_mtp SOURCES test_qwen35moe_mtp.cpp
                LIBS qwen35moe_mtp qwen35moe_mtp_kernels qwen35moe_batch qwen35moe_attn qwen35moe_moe
                     oblinfer_kernels_dense_ops oblinfer_kernels_quant oblinfer_core CUDA::cudart
                GPU MODEL ORACLE TIMEOUT 1800)

# MTP acceptance (K0 of plans/20261126_qwen36-spec-decode.md): the real trunk records its residual per step, the
# real drafter is replayed along those tokens in the MTP chain as one draft_chain() per position, and alpha1..alpha8
# come out with their counts and the expected tokens per verify step, per prompt and pooled, next to the measured
# cost of a chain that long (needs QWEN35MOE_SNAPSHOT; ~23 GB of GPU memory)
oblinfer_add_test(NAME model_qwen35moe_mtp_accept SOURCES test_qwen35moe_mtp_accept.cpp
                LIBS qwen35moe_decoder qwen35moe_uploader qwen35moe_capacity qwen35moe_mtp qwen35moe_mtp_kernels qwen35moe_batch
                     qwen35moe_prefill qwen35moe_prefill_attn qwen35moe_moe qwen35moe_attn qwen35moe_placement
                     qwen35moe_names
                     oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_core
                     CUDA::cudart
                GPU MODEL TIMEOUT 3600)

# Verify width (K2/K3 of plans/20261126_qwen36-spec-decode.md): step_batch(ids, n) against n single steps on the
# real checkpoint — n = 1 bit-identical to step(), identical ids for n = 2..4 (the gate) with the logits inside a
# 5e-2 smoke bound, and the ms-per-step table at 1024 and 258048 (needs QWEN35MOE_SNAPSHOT; ~23 GB)
oblinfer_add_test(NAME model_qwen35moe_step_batch SOURCES test_qwen35moe_step_batch.cpp
                LIBS qwen35moe_decoder qwen35moe_uploader qwen35moe_capacity qwen35moe_moe qwen35moe_attn qwen35moe_batch
                     qwen35moe_prefill qwen35moe_prefill_attn qwen35moe_placement qwen35moe_names oblinfer_kernels_gdn
                     oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart
                GPU MODEL TIMEOUT 3600)

# Image input through the full qwen35moe generator: shared tower on the freer card, MRoPE prefill, rope_delta
# decode/spec, prefix reuse around images, multi-chunk images. Needs QWEN35MOE_SNAPSHOT and two cards with room.
if(OBLINFER_ARCH_PACK STREQUAL "qwen35moe" AND TARGET oblinfer_serve)
  oblinfer_add_test(NAME model_qwen35moe_vision_generate SOURCES test_qwen35moe_vision_generate.cpp
                    LIBS oblinfer_model oblinfer_serve oblinfer_qwen3vl_vision
                    GPU MODEL TIMEOUT 3600)
endif()

# Image input through the full qwen38 generator: shared tower on the freer span, MRoPE chunk prefill,
# rope_delta decode/spec/graphs, reuse around images. Needs QWEN38_SNAPSHOT and two sm_120 cards with room.
if(OBLINFER_ARCH_PACK STREQUAL "qwen38" AND TARGET oblinfer_serve)
  oblinfer_add_test(NAME model_qwen38_vision_generate SOURCES test_qwen38_vision_generate.cpp
                    LIBS oblinfer_model oblinfer_serve oblinfer_qwen3vl_vision
                    GPU MODEL TIMEOUT 3600)
endif()

# DFlash block-diffusion drafter: the loader's refusals and its 64-byte sample check on a synthetic checkpoint
# the test writes itself, the block mask against a written-out 4x10 matrix, and the whole 6-layer forward against
# an FP64 host reference over four draft calls. With QWEN35MOE_DFLASH_SNAPSHOT (and QWEN35MOE_SNAPSHOT for the
# borrowed head) the real 0.772 GB checkpoint is loaded, inventory- and sample-checked, forward-compared and
# timed; it skips cleanly when the directory is absent (needs sm_120 for the synthetic part)
oblinfer_add_test(NAME model_qwen35moe_dflash SOURCES test_qwen35moe_dflash.cpp
                LIBS qwen35moe_dflash qwen35moe_dflash_kernels qwen35moe_batch oblinfer_kernels_quant
                     oblinfer_core CUDA::cudart
                GPU ORACLE TIMEOUT 3600)

# The qwen38 dense-hybrid name classifier: both published MTP variants (native 15-tensor head and the
# QAD grafted 11) and the QAD per-layer NVFP4/FP8 split of the GDN projections classify onto the same
# typed keys, the layer kinds and the MTP variant are detected, and every foreign name is rejected.
# With a names file argument it checks a real export's inventory line by line. Host only: no GPU, no
# model files.
oblinfer_add_test(NAME model_qwen38_names SOURCES test_qwen38_names.cpp LIBS qwen38_names TIMEOUT 120)

# The lfm3 GGUF name grammar + inventory checker (host-only), and its real-file pass over the two
# LFM3 GGUFs through the core reader (needs the files on this box; skips cleanly without them).
oblinfer_add_test(NAME model_lfm3_names SOURCES test_lfm3_names.cpp LIBS lfm3_names TIMEOUT 120)
oblinfer_add_test(NAME model_lfm3_data_check SOURCES test_lfm3_data_check.cpp
  LIBS lfm3_names oblinfer_core TIMEOUT 300)

# Step-4 gate: q8 gemv device-vs-fp64 on synthetic planes, and the loader's converted planes of the
# REAL ggufs (raw-block fp64 oracle + shared nvfp4 kernel vs its CPU reference). Needs a GPU and the
# files; skips cleanly without them.
oblinfer_add_test(NAME model_lfm3_gemv SOURCES test_lfm3_gemv.cpp
  LIBS lfm3_gemv lfm3_weights lfm3_names oblinfer_kernels_quant oblinfer_core CUDA::cudart GPU TIMEOUT 600)

# Step-5 gate: fused shortconv decode/chunk vs fp64 oracle + bitwise self-consistency, and the
# real-file in_proj->conv->out_proj composition chain.
oblinfer_add_test(NAME model_lfm3_shortconv SOURCES test_lfm3_shortconv.cpp
  LIBS lfm3_shortconv lfm3_gemv lfm3_weights lfm3_names oblinfer_kernels_quant oblinfer_core CUDA::cudart
  GPU TIMEOUT 600)

# Step-6 gate: norm_rope_store (tensor + runtime freqs paths) and attn_decode (n=1, 512, swa ring
# wrap) vs fp64 oracles; real-weights 2-token attention chain on a full and a sliding layer.
oblinfer_add_test(NAME model_lfm3_attn SOURCES test_lfm3_attn.cpp
  LIBS lfm3_attn lfm3_gemv lfm3_weights lfm3_names oblinfer_kernels_quant oblinfer_core CUDA::cudart
  GPU TIMEOUT 600)

# Step-7 gate: eager decoder greedy ids vs llama.cpp anchors (tools/lfm3/anchor.py captures).
# Short context demands 64/64 (engine replicates llama GPU's q8_1-activation GEMV numerics).
# The 32k case is a soft criterion (first_div >= 20 AND a near-tie at divergence): fp32 sums at
# that depth reorder differently between backends — llama's own CPU backend flips its GPU argmax
# at pos-0 (311 vs 442), so strict identity there would test accumulation ORDER, not the model.
# NVFP4-vs-Q8 reports the W4A16 divergence profile. Needs -L model to run (long eager prefills).
oblinfer_add_test(NAME model_lfm3_ids SOURCES test_lfm3_ids.cpp
  LIBS lfm3_decoder lfm3_attn lfm3_shortconv lfm3_gemv lfm3_weights lfm3_names
       oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart GPU MODEL TIMEOUT 3600)

# Step-8: graph-vs-eager id parity (hard) + tg at depths 400/8k/32k, both quant files.
oblinfer_add_test(NAME model_lfm3_bench SOURCES test_lfm3_bench.cpp
  LIBS lfm3_decoder lfm3_attn lfm3_shortconv lfm3_gemv lfm3_weights lfm3_names
       oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart GPU MODEL TIMEOUT 1800)

# Cold-stream q8_gemv GB/s (LFM3_Q8_GEMV_MODE=baseline|w4|qonce). No model file.
oblinfer_add_test(NAME model_lfm3_gemv_perf SOURCES test_lfm3_gemv_perf.cpp
  LIBS lfm3_gemv CUDA::cudart GPU TIMEOUT 180)

# The qwen38 placement planner: the tensor-parallel two-span arena from the derived (and, with a
# names file argument, the real) inventory sizes. The spans' byte totals must be equal, the split
# must cover every tensor, the 333-tensor vision tower is skipped, and the per-token reduction
# (cross-card sum) slots -- 408 native, 407 grafted -- are counted for the Phase 3 exchange
# budget. Host only: no GPU, no model files.
oblinfer_add_test(NAME model_qwen38_placement SOURCES test_qwen38_placement.cpp LIBS qwen38_placement qwen38_names TIMEOUT 120)

# Phase 1 end-to-end on the real checkpoint: the ring's exact sums, the uploaded planes byte-compared
# against the files, 16 greedy ids from the fixed anchor prompt, and a fresh-decoder rerun. Needs two
# sm_120 cards and a DaisyRose snapshot (QWEN38_SNAPSHOT or the built-in supra hub path); skips cleanly
# without either. Runs through /tmp/gpu-run.sh on supra (one 20-GB model per box at a time).
oblinfer_add_test(NAME model_qwen38_load SOURCES test_qwen38_load.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 3600)

# Phase 2 per-layer oracle: layers 0/1 (GDN) and 3 (full attention) of the real checkpoint against an
# independent FP64 host forward through the capture seam (dequant fp8/nvfp4 in double, engine's exact
# value-pres conversions replicated). Bounded residual ratio proves the row layouts, both group maps,
# the interleaved halves and the delta rule at the wiring level, layer by layer. Skips cleanly.
oblinfer_add_test(NAME model_qwen38_layers_double SOURCES test_qwen38_layers_double.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  MODEL ORACLE TIMEOUT 3600)

# Phase 3 depth bench: synthetic-depth decode tok/s + rounds/token, the row scoreboard rigs parse.
oblinfer_add_test(NAME model_qwen38_bench SOURCES test_qwen38_bench.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 3600)

# Phase 4-A drafter gate: greedy anchor run, teacher-forced MTP chains, per-depth alpha and E(n).
oblinfer_add_test(NAME model_qwen38_mtp SOURCES test_qwen38_mtp.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 3600)

# Optional FP8 storage of the qwen38 MTP block (QWEN38_MTP_FP8=1): the e4m3 codec against an independent
# nearest-code reference, and the conversion-quality report (relmaxdev + |delta| histogram) for the block's
# eight big matrices at init-like weight scales. Host only: no GPU, no model files.
oblinfer_add_test(NAME model_qwen38_mtp_fp8_quality SOURCES test_qwen38_mtp_fp8_quality.cpp
                LIBS qwen38_data TIMEOUT 120)

# model/prefill.cu feeds the drafter's prompt-cache rows (MtpDrafter::fill_cache_batch) in the same pass that
# ingests them when its `drafter` argument is set, so a consumer of the prefill driver links the MTP module too.
target_link_libraries(model_qwen35moe_decoder PRIVATE qwen35moe_mtp qwen35moe_mtp_kernels)
target_link_libraries(model_qwen35moe_bench PRIVATE qwen35moe_mtp qwen35moe_mtp_kernels)
target_link_libraries(model_qwen35moe_step_batch PRIVATE qwen35moe_mtp qwen35moe_mtp_kernels)

# Phase 5 P0 gate: chunked prompt ingestion (Decoder::prefill over step_batch, chunk 8) against the
# per-token step() ingest on a real greedy stream: next-id and 16-token continuation parity at
# L in {512, 1003 (ragged tail), 1024, 4096}, plus the per-token and chunked ingest rates.
oblinfer_add_test(NAME model_qwen38_prefill SOURCES test_qwen38_prefill.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 3600)

# Phase 5 P2 infrastructure: the real-context corpus builder. Greedy step() continuation of the anchor
# prompt out to QWEN38_CORPUS_N ids (default 131072), checkpointed to QWEN38_CORPUS_FILE every 8192 ids
# (reboot-resumable: supra's /tmp has been wiped three times since 2026-11-29). One-off background row.
oblinfer_add_test(NAME model_qwen38_corpus SOURCES test_qwen38_corpus.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 7200)

# Phase 5 P2: speculative decode measured on a REAL long prompt (the session corpus ids file), with the
# ids-identical-to-greedy invariant re-asserted at depth. Sequential double-decoder passes (memory).
oblinfer_add_test(NAME model_qwen38_spec_depth SOURCES test_qwen38_spec_depth.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 7200)

# Nemotron-H shapes: Lightning 30B and Bolt 74B block tables, per-block MoE geometry and context ceilings.
oblinfer_add_test(NAME model_nemotron_h_data SOURCES test_nemotron_h_data.cpp LIBS nemotron_h_data TIMEOUT 60)

# Nemotron-H config resolver: Lightning/Bolt dialects and the per-block MoE table.
oblinfer_add_test(NAME model_nemotron_h_config SOURCES test_nemotron_h_config.cpp
                LIBS nemotron_h_config nemotron_h_data TIMEOUT 60)

# Nemotron-H tensor-name classifier: exact cases plus optional full-index sweep.
oblinfer_add_test(NAME model_nemotron_h_names SOURCES test_nemotron_h_names.cpp
                LIBS nemotron_h_names TIMEOUT 120)

# Nemotron-H placement: synthetic 88-layer invariants plus optional real-index fit check.
oblinfer_add_test(NAME model_nemotron_h_placement SOURCES test_nemotron_h_placement.cpp
                LIBS nemotron_h_placement nemotron_h_names nemotron_h_config oblinfer_core TIMEOUT 120)

# Nemotron-H upload: host-side missing-scale rejection; real two-card load with NEMOTRON_H_SNAPSHOT.
oblinfer_add_test(NAME model_nemotron_h_upload SOURCES test_nemotron_h_upload.cpp
                LIBS nemotron_h_uploader nemotron_h_placement nemotron_h_names nemotron_h_config oblinfer_core
                CUDA::cudart GPU MODEL TIMEOUT 1800)

# Nemotron-H decode against the real Lightning snapshot; needs NEMOTRON_H_SNAPSHOT and two GPUs.
oblinfer_add_test(NAME model_nemotron_h_decode SOURCES test_nemotron_h_decode.cpp
                LIBS nemotron_h_model nemotron_h_decoder nemotron_h_prefill nemotron_h_mtp nemotron_h_dflash
                     nemotron_h_uploader nemotron_h_mamba nemotron_h_moe nemotron_h_attn
                     nemotron_h_placement nemotron_h_names oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart
                     GPU MODEL TIMEOUT 1800)

# Nemotron-H chunked prefill against real Lightning weights; needs NEMOTRON_H_SNAPSHOT and two GPUs.
oblinfer_add_test(NAME model_nemotron_h_prefill SOURCES test_nemotron_h_prefill.cpp
                LIBS nemotron_h_prefill nemotron_h_decoder nemotron_h_uploader nemotron_h_mamba nemotron_h_moe
                     nemotron_h_attn nemotron_h_placement nemotron_h_names oblinfer_kernels_dense_ops oblinfer_core
                     CUDA::cudart GPU MODEL TIMEOUT 1800)

oblinfer_add_test(NAME model_nemotron_h_mtp SOURCES test_nemotron_h_mtp.cpp
                LIBS nemotron_h_mtp nemotron_h_decoder nemotron_h_attn nemotron_h_moe nemotron_h_uploader oblinfer_kernels_quant CUDA::cudart
                GPU MODEL ORACLE TIMEOUT 1800)

# Lightning DFlash block drafter: real draft checkpoint + target lm_head, six-layer FP64 oracle, loader refusals.
oblinfer_add_test(NAME model_nemotron_h_dflash SOURCES test_nemotron_h_dflash.cpp
                LIBS nemotron_h_dflash nemotron_h_decoder nemotron_h_mtp nemotron_h_attn oblinfer_kernels_quant oblinfer_core CUDA::cudart
                GPU MODEL ORACLE TIMEOUT 1800)

# Diagnostic: per-layer residual diff of step_chunk vs step_batch on identical tokens (report-only;
# it locates the width-8 step_chunk divergence that failed the forced probe). Sequential double load.
oblinfer_add_test(NAME model_qwen38_chunk_audit SOURCES test_qwen38_chunk_audit.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 3600)

# D-20261204-04 L1: the ported real-model quality gate (PPL/KL/top1/top5 vs a saved reference arm).
# Not a ctest by default: it needs QWEN38_QUAL_IDS + a saved reference bin; run it explicitly.
add_executable(model_qwen38_prefill_quality test_qwen38_prefill_quality.cpp)
target_link_libraries(model_qwen38_prefill_quality PRIVATE
  qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
  oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_text CUDA::cudart)
target_include_directories(model_qwen38_prefill_quality PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(model_qwen38_prefill_quality PROPERTIES FOLDER tests/model)

# Item-5 acceptance probe (M5/R4): teacher-forced divergence counts + rates across scalar step(),
# step_batch(n=1), and step_batch(n=4) verify windows — decides whether path unification is plumbing
# or numerics work. Sequential triple load.
oblinfer_add_test(NAME model_qwen38_unify_probe SOURCES test_qwen38_unify_probe.cpp
  LIBS qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader qwen38_collective qwen38_attn qwen38_placement qwen38_names
       oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops CUDA::cudart
  GPU MODEL TIMEOUT 1200)
