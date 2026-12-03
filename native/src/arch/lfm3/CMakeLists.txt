# lfm3: header-only at scaffold stage. The INTERFACE target carries the pack's include root and the
# constants header; the name classifier and inventory checker are host-only objects compiled on every
# build so they cannot rot. Nothing here links into oblinfer unless OBLINFER_ARCH_PACK=lfm3.
add_library(lfm3_data INTERFACE)
target_include_directories(lfm3_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(lfm3_data INTERFACE model/model_data.h)

add_library(lfm3_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(lfm3_data_check PRIVATE lfm3_data)

# GGUF name grammar + whole-file inventory checker. Host-only: no CUDA, no core/ headers; the
# model_lfm3_* tests link it (and oblinfer_core in the data-check test for the real-file pass).
add_library(lfm3_names OBJECT model/tensor_names.cpp)
target_include_directories(lfm3_names PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_names PRIVATE lfm3_data)

# Q8_0 decode GEMV over loader planes (the NVFP4 path reuses kernels/quant nvfp4_gemv on the
# loader-split planes; no new fp4 math here by design). Compiled on every build.
add_library(lfm3_gemv OBJECT kernels/quant/q8_gemv.cu)
oblinfer_cuda_target(lfm3_gemv)
target_include_directories(lfm3_gemv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_gemv PRIVATE lfm3_data CUDA::cudart)

# Attention kernels: per-head q/k RMS + NeoX rope + KV cache store, and warp-per-head flash-decode
# with the sigmoid head gate folded in. Semantics pinned from llama.cpp 51ab45e3c lfm3.cpp 2026-12-02.
add_library(lfm3_attn OBJECT kernels/attn/attn.cu)
oblinfer_cuda_target(lfm3_attn)
target_include_directories(lfm3_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_attn PRIVATE lfm3_data CUDA::cudart)

# Fused shortconv (b*x -> 7-tap depthwise causal conv with per-channel [6] state -> c gate), the
# pack's one genuinely new op. Semantics copied from llama.cpp 51ab45e3c's lfm-base + CPU ssm_conv.
add_library(lfm3_shortconv OBJECT kernels/shortconv.cu)
oblinfer_cuda_target(lfm3_shortconv)
target_include_directories(lfm3_shortconv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_shortconv PRIVATE lfm3_data CUDA::cudart)

# Eager decoder: the verified units wired into one-token step + tied-vocab argmax (step 7).
add_library(lfm3_decoder OBJECT model/decoder.cu)
oblinfer_cuda_target(lfm3_decoder)
target_include_directories(lfm3_decoder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_decoder PUBLIC lfm3_attn lfm3_shortconv lfm3_gemv lfm3_weights
  oblinfer_kernels_quant oblinfer_kernels_dense_ops oblinfer_core PRIVATE lfm3_data CUDA::cudart)

# GGUF -> device planes loader (host code + cudart memcpy; single-card arena). Needs the core reader.
add_library(lfm3_weights OBJECT model/weights.cpp)
target_include_directories(lfm3_weights PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_weights PUBLIC oblinfer_core PRIVATE lfm3_names lfm3_data CUDA::cudart)
