add_library(oblinfer_kernels_prefill STATIC
  attention.cu
  moe.cu
  wgemm.cu
  rows.cu
  gemm.cpp
)
oblinfer_cuda_target(oblinfer_kernels_prefill)
oblinfer_internal_includes(oblinfer_kernels_prefill)
target_include_directories(oblinfer_kernels_prefill PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_prefill PUBLIC oblinfer_core CUDA::cudart CUDA::cublasLt)
