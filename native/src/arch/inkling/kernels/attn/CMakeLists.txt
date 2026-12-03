add_library(oblinfer_kernels_attn STATIC
  attn.cu
)
oblinfer_cuda_target(oblinfer_kernels_attn)
oblinfer_internal_includes(oblinfer_kernels_attn)
target_include_directories(oblinfer_kernels_attn PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_attn PUBLIC oblinfer_core oblinfer_kernels_common CUDA::cudart)
