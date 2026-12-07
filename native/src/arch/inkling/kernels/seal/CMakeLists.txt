add_library(oblinfer_kernels_seal STATIC
  seal_kernels.cu
)
oblinfer_cuda_target(oblinfer_kernels_seal)
oblinfer_internal_includes(oblinfer_kernels_seal)
target_include_directories(oblinfer_kernels_seal PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_seal PUBLIC oblinfer_core CUDA::cudart)
