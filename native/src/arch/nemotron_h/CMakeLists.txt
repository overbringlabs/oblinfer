# nemotron_h: header-only for now. The INTERFACE target carries the pack's include root (so sources keep including
# "model/..." and "kernels/...") and the constants header; the OBJECT target compiles that header on every build.
# Nothing here is linked into oblinfer unless OBLINFER_ARCH_PACK=nemotron_h.
add_library(nemotron_h_data INTERFACE)
target_include_directories(nemotron_h_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(nemotron_h_data INTERFACE model/model_data.h)

add_library(nemotron_h_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(nemotron_h_data_check PRIVATE nemotron_h_data)

# Checkpoint config resolver: flat Lightning and nested Bolt llm_config dialects.
add_library(nemotron_h_config STATIC model/config.cpp)
target_include_directories(nemotron_h_config PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(nemotron_h_config PUBLIC nemotron_h_data)

# Tensor-name classifier: maps checkpoint keys to load sites, scales, layer/expert indices.
add_library(nemotron_h_names STATIC model/tensor_names.cpp)
target_include_directories(nemotron_h_names PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)

# Two-device layer placement and the weight-block container.
add_library(nemotron_h_placement STATIC model/placement.cpp)
target_include_directories(nemotron_h_placement PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_placement PUBLIC nemotron_h_config nemotron_h_names oblinfer_core)

# Streaming two-device safetensors upload into the placement arenas.
add_library(nemotron_h_uploader STATIC model/uploader.cpp)
target_include_directories(nemotron_h_uploader PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_uploader PUBLIC nemotron_h_placement nemotron_h_config nemotron_h_names oblinfer_core CUDA::cudart)

# Mamba-2 mixer: causal conv1d, selective SSM scan and gated RMSNorm at the two checkpoint shapes.
add_library(nemotron_h_mamba STATIC kernels/mamba/mamba.cu)
oblinfer_cuda_target(nemotron_h_mamba)
target_include_directories(nemotron_h_mamba PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_mamba PUBLIC oblinfer_kernels_quant CUDA::cudart)

# MoE router and squared-ReLU NVFP4 experts (Lightning and the per-block Bolt configs).
add_library(nemotron_h_moe STATIC kernels/moe/router.cu kernels/moe/experts.cu)
oblinfer_cuda_target(nemotron_h_moe)
target_include_directories(nemotron_h_moe PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_moe PUBLIC nemotron_h_data oblinfer_kernels_quant CUDA::cudart)

# Full GQA attention: FP8 KV decode and chunked prefill. No rotary embedding, no q/k norm.
add_library(nemotron_h_attn STATIC kernels/attn/decode_attn.cu kernels/attn/decode_split.cu
            kernels/attn/prefill_attn.cu)
oblinfer_cuda_target(nemotron_h_attn)
target_include_directories(nemotron_h_attn PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_attn PUBLIC CUDA::cudart)

# Two-device decode runtime over Mamba / MoE / attention and the final LM head.
add_library(nemotron_h_decoder STATIC model/decoder.cu)
oblinfer_cuda_target(nemotron_h_decoder)
target_include_directories(nemotron_h_decoder PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_decoder PUBLIC nemotron_h_uploader nemotron_h_mamba nemotron_h_moe
                      nemotron_h_attn oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart)

# Chunked prefill shares the decoder's layers, states and KV caches.
add_library(nemotron_h_prefill STATIC model/prefill.cu)
oblinfer_cuda_target(nemotron_h_prefill)
target_include_directories(nemotron_h_prefill PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_prefill PUBLIC nemotron_h_decoder nemotron_h_mamba nemotron_h_moe
                      nemotron_h_attn oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart)

# MTP draft head (Lightning): one attention + one MoE physical layer, borrows base embed/lm_head.
add_library(nemotron_h_mtp STATIC model/mtp.cu)
target_include_directories(nemotron_h_mtp PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(nemotron_h_mtp PUBLIC nemotron_h_decoder nemotron_h_attn nemotron_h_moe nemotron_h_names nemotron_h_config nemotron_h_data oblinfer_kernels_quant oblinfer_core CUDA::cudart)

# DFlash block-diffusion drafter (Lightning): borrows the target lm_head, shares the block kernels with the
# qwen35moe pack, and adds only the YaRN rope + NVFP4 graph it needs.
add_library(nemotron_h_dflash STATIC model/dflash.cu)
oblinfer_cuda_target(nemotron_h_dflash)
target_include_directories(nemotron_h_dflash PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(nemotron_h_dflash PUBLIC nemotron_h_config nemotron_h_data qwen35moe_dflash_kernels
                      oblinfer_kernels_dense_ops oblinfer_kernels_quant oblinfer_core CUDA::cudart)

# One-request generator (the make_generator entry point oblinfer links when this pack is selected).
add_library(nemotron_h_model STATIC model/generator.cpp)
target_include_directories(nemotron_h_model PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nemotron_h_model PUBLIC nemotron_h_config nemotron_h_data nemotron_h_uploader
                      nemotron_h_decoder nemotron_h_prefill nemotron_h_mtp nemotron_h_dflash
                      oblinfer_kernels_dense_ops oblinfer_core CUDA::cudart)
if(OBLINFER_ARCH_PACK STREQUAL "nemotron_h")
  add_library(oblinfer_model ALIAS nemotron_h_model)
endif()
