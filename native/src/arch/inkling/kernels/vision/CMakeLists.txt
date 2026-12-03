# oblinfer_kernels_vision: elementwise kernels of the vision tower (its matrix products use
# kernels::prefill::Gemm).
add_library(oblinfer_kernels_vision STATIC
  vision.cu
)
oblinfer_cuda_target(oblinfer_kernels_vision)
oblinfer_internal_includes(oblinfer_kernels_vision)
target_include_directories(oblinfer_kernels_vision PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling)
target_link_libraries(oblinfer_kernels_vision PUBLIC oblinfer_core CUDA::cudart)
