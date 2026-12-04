# qwen35moe: header-only for now. The INTERFACE target carries the pack's include root (so sources keep including
# "model/..." and "kernels/...") and the constants header; the OBJECT target compiles that header on every build.
# Nothing here is linked into oblinfer unless OBLINFER_ARCH_PACK=qwen35moe.
add_library(qwen35moe_data INTERFACE)
target_include_directories(qwen35moe_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(qwen35moe_data INTERFACE model/model_data.h)

add_library(qwen35moe_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(qwen35moe_data_check PRIVATE qwen35moe_data)

# Host-only tensor-name classifier (and, later, the placement planner): compiled on every build so it cannot rot,
# and not linked into oblinfer. The model_qwen35moe_names test links it.
add_library(qwen35moe_names OBJECT model/tensor_names.cpp)
target_include_directories(qwen35moe_names PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_names PRIVATE qwen35moe_data)

# Placement planner: dense slots and one packed expert block per MoE layer, from the checkpoint's real tensor
# sizes. Host only, like the name classifier.
add_library(qwen35moe_placement OBJECT model/placement.cpp)

# Capacity: the cache/context ladder both the uploader and the decoder read, so the fit and the allocation cannot
# disagree. Header-only CUDA-free logic plus its table; no GPU, no CUDA headers beyond the KvType enum.
add_library(qwen35moe_capacity OBJECT model/capacity.cpp)
target_include_directories(qwen35moe_capacity PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(qwen35moe_placement PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_placement PRIVATE qwen35moe_data qwen35moe_names)

# Decode attention of the full-attention layers (head 256, 2 KV heads, BF16 cache) and the position-band plan
# that reads it from both cards at once. Compiled on every build like the other shared kernels; the
# kernels_qwen35moe_attn tests link it.
add_library(qwen35moe_attn OBJECT kernels/attn/decode_attn.cu kernels/attn/rope_norm.cu kernels/attn/kv_bands.cu)
oblinfer_cuda_target(qwen35moe_attn)
target_include_directories(qwen35moe_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_attn PRIVATE qwen35moe_data CUDA::cudart)

# MoE decode: router (top-8 over 256 experts) and, next, the grouped expert kernels.
add_library(qwen35moe_moe OBJECT kernels/moe/router.cu kernels/moe/moe_apply.cu kernels/moe/shared_expert.cu
                                  kernels/moe/fused_experts.cu)
oblinfer_cuda_target(qwen35moe_moe)
target_include_directories(qwen35moe_moe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_moe PUBLIC oblinfer_kernels_quant PRIVATE qwen35moe_data CUDA::cudart)

# Streaming upload into the placement plan: index + headers from core/safetensors, chunked reads, pinned
# staging, one H2D per chunk. Needs CUDA and oblinfer_core.
add_library(qwen35moe_uploader OBJECT model/uploader.cpp)
oblinfer_cuda_target(qwen35moe_uploader)
target_include_directories(qwen35moe_uploader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_uploader PUBLIC oblinfer_core PRIVATE qwen35moe_data qwen35moe_placement CUDA::cudart)

# The decoder driver: layer dispatch over the verified kernels, KV caches, greedy sampling. The two-card sum is
# compiled into this target as well as into qwen35moe_collective: the decoder's consumers list their objects
# explicitly (OBJECT libraries do not propagate them), and the tensor-parallel step in model/decoder.cu calls
# it. No binary links both objects, so the double compile costs nothing but build time.
# model/prefill.cu is the prompt driver on top of the batch block: chunks of BATCH_MAX rows per weight pass.
add_library(qwen35moe_decoder OBJECT model/decoder.cu model/decode_graph.cu model/collective.cu model/prefill.cu)
oblinfer_cuda_target(qwen35moe_decoder)
target_include_directories(qwen35moe_decoder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_decoder PUBLIC qwen35moe_uploader qwen35moe_moe qwen35moe_attn qwen35moe_batch
                                            qwen35moe_prefill qwen35moe_prefill_attn
                                            oblinfer_kernels_gdn
                                            oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_core
                                            oblinfer_qwen3vl_vision
                      PRIVATE qwen35moe_data CUDA::cudart)

# Verify-width (n-token) kernels of the S8 verify path: batched dense GEMVs, deduplicated routed experts,
# n-query full attention over one cache, and the register-staged GDN recurrence. Standalone by contract —
# nothing under kernels/moe, kernels/attn or model includes them, so agent C can build and test them while
# the decoder and the single-token kernels are being edited elsewhere.
add_library(qwen35moe_batch OBJECT kernels/batch/batch_gemv.cu kernels/batch/batch_moe.cu
                                    kernels/batch/batch_attn.cu kernels/batch/batch_gdn.cu)
oblinfer_cuda_target(qwen35moe_batch)
target_include_directories(qwen35moe_batch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_batch PUBLIC qwen35moe_attn oblinfer_kernels_quant
                      PRIVATE qwen35moe_data oblinfer_kernels_gdn CUDA::cudart)

# Prefill-width batched GEMM: the dense 64x64 tile in its fp32-FFMA and mma-f16 forms over FP8/NVFP4/BF16
# weights, and the grouped expert GEMM over a chunk's compaction. Standalone in the same sense as the
# verify-width pack: nothing under model/ or kernels/moe includes it, so this compiles and tests alone.
add_library(qwen35moe_prefill OBJECT kernels/prefill/prefill_gemm.cu kernels/prefill/prefill_moe.cu)
oblinfer_cuda_target(qwen35moe_prefill)
target_include_directories(qwen35moe_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_prefill PUBLIC qwen35moe_batch
                      PRIVATE qwen35moe_data CUDA::cudart)

# MTP drafter (spec-decode K4): the head's own Q4_0 K/V cache format on top of the shipped split/combine kernels
# and the BF16 routed-expert path the NVFP4 trunk kernels do not cover.
add_library(qwen35moe_mtp_kernels OBJECT kernels/mtp/mtp_attn.cu kernels/mtp/mtp_experts.cu)
oblinfer_cuda_target(qwen35moe_mtp_kernels)
target_include_directories(qwen35moe_mtp_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_mtp_kernels PUBLIC qwen35moe_attn qwen35moe_moe
                      PRIVATE qwen35moe_data CUDA::cudart)

# Loader, forward and cache of the MTP head, standalone: it takes the 19 tensors from a snapshot directory and
# borrows the trunk's embedding table and lm_head.
add_library(qwen35moe_mtp OBJECT model/mtp.cu)
oblinfer_cuda_target(qwen35moe_mtp)
target_include_directories(qwen35moe_mtp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_mtp PUBLIC qwen35moe_mtp_kernels qwen35moe_attn qwen35moe_moe
                      oblinfer_kernels_dense_ops oblinfer_kernels_quant oblinfer_core oblinfer_qwen3vl_vision
                      PRIVATE qwen35moe_data CUDA::cudart)

# DFlash block-diffusion drafter (TODO 06): the per-row passes over a 16-position block and the block-mask
# attention (context rows by window, block rows bidirectionally), standalone like the MTP head's kernels.
add_library(qwen35moe_dflash_kernels OBJECT kernels/dflash/dflash_attn.cu kernels/dflash/dflash_ops.cu)
oblinfer_cuda_target(qwen35moe_dflash_kernels)
target_include_directories(qwen35moe_dflash_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_dflash_kernels PRIVATE qwen35moe_data CUDA::cudart)

# Loader, per-layer BF16 K/V caches and the parallel forward of the DFlash drafter: it takes the checkpoint's 69
# BF16 tensors from a snapshot directory and borrows the trunk's embedding table and lm_head.
add_library(qwen35moe_dflash OBJECT model/dflash.cu)
oblinfer_cuda_target(qwen35moe_dflash)
target_include_directories(qwen35moe_dflash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_dflash PUBLIC qwen35moe_dflash_kernels oblinfer_kernels_quant oblinfer_core
                      PRIVATE qwen35moe_data CUDA::cudart)

# The tensor-parallel collective: the two-card sum of a partial row block, all of it enqueue-only so it can sit
# inside a captured step (model/collective.h states the capture contract). Depends on nothing but cudart, so the
# placement and upload tests can link it on their own.
add_library(qwen35moe_collective OBJECT model/collective.cu)
oblinfer_cuda_target(qwen35moe_collective)
target_include_directories(qwen35moe_collective PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_collective PRIVATE qwen35moe_data CUDA::cudart)

# Serving entry point (apps/serve binds oblinfer::model::make_generator): built only when this pack
# is THE selected pack — one model library per server binary (OBLINFER_ARCH_PACK convention).
if(OBLINFER_ARCH_PACK STREQUAL "qwen35moe")
  add_library(oblinfer_model STATIC model/generator.cpp)
  oblinfer_cuda_target(oblinfer_model)
  target_include_directories(oblinfer_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(oblinfer_model PUBLIC
    qwen35moe_decoder qwen35moe_mtp qwen35moe_mtp_kernels qwen35moe_prefill qwen35moe_prefill_attn
    qwen35moe_batch qwen35moe_moe qwen35moe_attn qwen35moe_uploader qwen35moe_placement
    qwen35moe_capacity qwen35moe_names
    oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops
    oblinfer_qwen3vl_vision oblinfer_image CUDA::cudart)
endif()

# Prefill-width full attention: a whole chunk of query rows (64..512) against the layer's cache in one pass,
# causal inside the chunk, with the decode path's split-K combine for the widths that cannot fill the card on
# query tiles alone. Standalone like the verify-width pack: nothing under model/ or kernels/moe includes it.
add_library(qwen35moe_prefill_attn OBJECT kernels/attn/prefill_flash.cu)
oblinfer_cuda_target(qwen35moe_prefill_attn)
target_include_directories(qwen35moe_prefill_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen35moe_prefill_attn PRIVATE qwen35moe_data CUDA::cudart)
