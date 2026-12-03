# Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for oblinfer.
add_library(oblinfer_kernels_head STATIC
  head.cu
)
oblinfer_cuda_target(oblinfer_kernels_head)
oblinfer_internal_includes(oblinfer_kernels_head)
target_include_directories(oblinfer_kernels_head PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_head PUBLIC oblinfer_core CUDA::cudart)
