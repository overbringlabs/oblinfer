# The shared Qwen3.5/3.6/3.8 vision tower (transformers Qwen3_5VisionModel, 333 BF16 tensors):
# linked by the qwen35moe and qwen38 packs and by its own oracle tests. Built on every pack.
add_library(oblinfer_qwen3vl_vision STATIC
  gemm.cu
  kernels.cu
  encoder.cpp
)
oblinfer_cuda_target(oblinfer_qwen3vl_vision)
oblinfer_internal_includes(oblinfer_qwen3vl_vision)
target_include_directories(oblinfer_qwen3vl_vision PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(oblinfer_qwen3vl_vision PUBLIC oblinfer_core CUDA::cudart)  # no cublasLt: see gemm.cu
