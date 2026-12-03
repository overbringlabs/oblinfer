add_library(oblinfer_kernels_dense STATIC
  gemv.cu
  mix.cu
  gates.cu
  router.cu
)
oblinfer_cuda_target(oblinfer_kernels_dense)
oblinfer_internal_includes(oblinfer_kernels_dense)
target_include_directories(oblinfer_kernels_dense PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_dense PUBLIC oblinfer_core oblinfer_kernels_common CUDA::cudart)
