# Unquantized dense ops shared by the packs: bf16 GEMV, RMSNorm, embedding rows. Compiled on every build.
add_library(oblinfer_kernels_dense_ops OBJECT dense_ops.cu)
oblinfer_cuda_target(oblinfer_kernels_dense_ops)
target_include_directories(oblinfer_kernels_dense_ops PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(oblinfer_kernels_dense_ops PUBLIC CUDA::cudart)
