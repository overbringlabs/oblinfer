# qwen4: header-only for now (T-20261205-01 slice 1). The INTERFACE target carries the pack's include root and
# the constants header; the OBJECT targets compile them on every build so they cannot rot. Nothing here is linked
# into oblinfer unless OBLINFER_ARCH_PACK=qwen4. QSA/GR/PLE kernels and the placement/uploader land in later
# slices and append their targets here, the way qwen35moe grew.
add_library(qwen4_data INTERFACE)
target_include_directories(qwen4_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(qwen4_data INTERFACE model/model_data.h)

add_library(qwen4_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(qwen4_data_check PRIVATE qwen4_data)

# Host-only tensor-name classifier: compiled on every build so it cannot rot, and not linked into oblinfer.
# The model_qwen4_names test links it.
add_library(qwen4_names OBJECT model/tensor_names.cpp)
target_include_directories(qwen4_names PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_names PRIVATE qwen4_data)

# Slice 2 (T-20261205-01): QSA decode kernels - indexer query norm+rope, per-block scores, radix block
# selection, block-sparse gated attend - and their FP64 host oracles. OBJECT library, built on every build
# like the pack's header targets; the kernels_qwen4_qsa test links it.
add_library(qwen4_qsa OBJECT kernels/qsa/qsa_indexer.cu kernels/qsa/qsa_ref.cpp)
oblinfer_cuda_target(qwen4_qsa)
target_include_directories(qwen4_qsa PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_qsa PRIVATE qwen4_data CUDA::cudart)

# Slice 3 (T-20261205-01): gated residual (hyper-connection) decode kernels - build_hc_mix / build_hc_combine
# - and their FP64 host oracles with the rival-reading switches. OBJECT library; the kernels_qwen4_gr test
# links it. Shapes are runtime arguments, so no qwen4_data dependency.
add_library(qwen4_gr OBJECT kernels/gr/gr.cu kernels/gr/gr_ref.cpp)
oblinfer_cuda_target(qwen4_gr)
target_include_directories(qwen4_gr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_gr PRIVATE qwen4_data CUDA::cudart)