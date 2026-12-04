# qwen38: header-only for now. The INTERFACE target carries the pack's include root (so sources keep including
# "model/..." and "kernels/..."), the constants header, and the compile-time shape selector. The OBJECT target
# compiles that header on every build and instantiates all three shapes.
# Nothing here is linked into oblinfer unless OBLINFER_ARCH_PACK=qwen38.
set(OBLINFER_QWEN38_SHAPE 27 CACHE STRING "Qwen3.5/3.8 dense-hybrid shape: 27 (Shape27), 9 (Shape9), or 4 (Shape4)")
set_property(CACHE OBLINFER_QWEN38_SHAPE PROPERTY STRINGS 27 9 4)
if(NOT OBLINFER_QWEN38_SHAPE MATCHES "^(27|9|4)$")
  message(FATAL_ERROR "OBLINFER_QWEN38_SHAPE=${OBLINFER_QWEN38_SHAPE}: expected 27, 9, or 4")
endif()

add_library(qwen38_data INTERFACE)
target_include_directories(qwen38_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(qwen38_data INTERFACE model/model_data.h)
target_compile_definitions(qwen38_data INTERFACE OBLINFER_QWEN38_SHAPE=${OBLINFER_QWEN38_SHAPE})

add_library(qwen38_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(qwen38_data_check PRIVATE qwen38_data)

# Host-only tensor-name classifier: compiled on every build so it cannot rot, and not linked into
# oblinfer. The model_qwen38_names test links it.
add_library(qwen38_names OBJECT model/tensor_names.cpp)
target_include_directories(qwen38_names PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_names PRIVATE qwen38_data)

# Placement planner: the tensor-parallel two-span arena from the checkpoint's real sizes, and the
# Phase 0 deriver of those sizes from the inventory. Host only, like the name classifier.
add_library(qwen38_placement OBJECT model/placement.cpp)
target_include_directories(qwen38_placement PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_placement PRIVATE qwen38_names qwen38_data)

# Zero-copy exchange ring for the tensor-parallel step: the summing round only (every projection is
# input-split; lm_head halves never cross). CUDA; compiled on every build so it cannot rot.
add_library(qwen38_collective OBJECT model/collective.cu)
oblinfer_cuda_target(qwen38_collective)
target_include_directories(qwen38_collective PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_collective PRIVATE qwen38_data CUDA::cudart)

# Attention kernels: q/k norm + partial rotary, and decode attention with head-range and KV-head-plane
# support. Copied from the qwen35moe pack's shape (the plan's reuse rule: copy the shape, own it here),
# with head constants derived from Qwen38Shape so one source serves 27/9/4.
add_library(qwen38_attn OBJECT kernels/attn/decode_attn.cu kernels/attn/rope_norm.cu
                                 kernels/attn/prefill_flash.cu)
oblinfer_cuda_target(qwen38_attn)
target_include_directories(qwen38_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_attn PRIVATE qwen38_data CUDA::cudart)

# TP-only uploader: real headers to placement to two per-span arenas, with the column-plane gather and
# the host read of the 0-D scales. Streaming uploads and pinned staging come from oblinfer_core.
add_library(qwen38_uploader OBJECT model/uploader.cpp)
target_include_directories(qwen38_uploader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_uploader PUBLIC oblinfer_core
  PRIVATE qwen38_data qwen38_names qwen38_placement CUDA::cudart)

# Verify-width batch kernels (Phase 4): the pack copies of qwen35moe's batch_gemv (argmax_rows extended
# with per-row values for the TP head merge) and batch_gdn (staged n-position scan, conv roll, gates and
# gated-norm rows). Kept out of qwen38_decoder so the kernel units can be tested without the step.
add_library(qwen38_batch OBJECT kernels/batch/batch_gemv.cu kernels/batch/batch_gdn.cu
                                 kernels/batch/batch_attn.cu)
oblinfer_cuda_target(qwen38_batch)
target_include_directories(qwen38_batch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_batch PUBLIC qwen38_attn oblinfer_kernels_gdn oblinfer_kernels_quant
  PRIVATE qwen38_data CUDA::cudart)

# One-token tensor-parallel decode step: the tables resolve from the plan's slots, the GEMVs and the GDN
# recurrence come from the shared kernel units, the mixer from this pack's attention copy, and every
# matmul reduction from the exchange ring above. The Phase-3 graph unit captures each card's step as
# one CUDA graph and patches the per-replay token/position (decode_graph.h). The Phase-4 drafter is the
# MTP block replay with its own KV planes; its chain head rides the batch unit above.
add_library(qwen38_decoder OBJECT model/decoder.cu model/decode_graph.cu model/mtp.cu model/prefill.cu model/chunk.cu)
oblinfer_cuda_target(qwen38_decoder)
target_include_directories(qwen38_decoder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_decoder PUBLIC qwen38_uploader qwen38_collective qwen38_attn qwen38_batch qwen38_prefill
  oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_qwen3vl_vision
  PRIVATE qwen38_data CUDA::cudart)

# Serving entry point (apps/serve binds oblinfer::model::make_generator): built only when this pack
# is THE selected pack - one model library per server binary (OBLINFER_ARCH_PACK convention).
if(OBLINFER_ARCH_PACK STREQUAL "qwen38")
  add_library(oblinfer_model STATIC model/generator.cpp)
  oblinfer_cuda_target(oblinfer_model)
  target_include_directories(oblinfer_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(oblinfer_model PUBLIC qwen38_decoder qwen38_prefill qwen38_batch qwen38_uploader
    qwen38_collective qwen38_attn qwen38_placement qwen38_names
    oblinfer_core oblinfer_kernels_gdn oblinfer_kernels_quant oblinfer_kernels_dense_ops
    oblinfer_qwen3vl_vision CUDA::cudart)
endif()

# NVFP4 decode GEMV variants beside the shared quant unit: the constant-LUT decode (V2), the same decode
# with read-only tables (V4), and the block-per-lane restructure (V3). Every variant carries the shared
# kernel's decoded values, so both TUs must build with the same --fmad setting (the default) or the
# bitwise test splits on the last bit. Not linked into the decoder yet; the kernels_qwen38_nvfp4_gemv2
# test measures them against the shared nvfp4 and fp8 kernels.
add_library(qwen38_nvfp4_gemv2 OBJECT kernels/quant/nvfp4_gemv2.cu)
oblinfer_cuda_target(qwen38_nvfp4_gemv2)
target_include_directories(qwen38_nvfp4_gemv2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_nvfp4_gemv2 PRIVATE qwen38_data CUDA::cudart)

# Prefill-width GEMMs (Phase 5 P3): the qwen38 copy of the sibling pack's tile engine — fp8/nvfp4/bf16
# dense spans at 128-row x 64-token tiles, Ffma / MmaF16 / Fp4Mma forms. Header dependency is this pack's
# own batch_dequant (identical bd:: surface, verified at port). Not yet linked into qwen38_decoder: the
# chunked driver lands with the P3b gate.
add_library(qwen38_prefill OBJECT kernels/prefill/prefill_gemm.cu)
oblinfer_cuda_target(qwen38_prefill)
target_include_directories(qwen38_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen38_prefill PRIVATE qwen38_data qwen38_batch CUDA::cudart)
