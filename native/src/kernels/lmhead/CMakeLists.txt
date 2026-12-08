# The jmeans-MXFP6 exact-argmax lm_head shared by the 2048-wide Qwen packs (provenance: qwen4
# PR-5f; moved out of arch/qwen4 by the funded cross-pack port D-20261208-03 / P-20261208-02).
# Exact by construction against each adopting pack's reference head order - the seed dots and the
# survivor re-score must reproduce THAT order (see lmhead_jmeans.h). Compiled on every build;
# qwen4 links it through the qwen4_head INTERFACE alias, qwen35moe adoption (step 2) links it
# directly, inkling (step 4) needs the 2304 layout parameterized first.
add_library(oblinfer_kernels_lmhead STATIC lmhead_jmeans.cu lmhead_ref.cpp)
oblinfer_cuda_target(oblinfer_kernels_lmhead)
target_include_directories(oblinfer_kernels_lmhead PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(oblinfer_kernels_lmhead PUBLIC CUDA::cudart)
