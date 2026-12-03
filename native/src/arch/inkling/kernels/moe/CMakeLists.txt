add_library(oblinfer_kernels_moe STATIC
  moe.cu
  dequant.cu
)
oblinfer_cuda_target(oblinfer_kernels_moe)
oblinfer_internal_includes(oblinfer_kernels_moe)
target_include_directories(oblinfer_kernels_moe PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_moe PUBLIC oblinfer_core oblinfer_kernels_common CUDA::cudart)
