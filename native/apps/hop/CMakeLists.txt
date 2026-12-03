# oblinfer-hop: EP step 3 probe. Measures the pinned-host expert hop between two devices; needs two GPUs.
add_executable(oblinfer-hop main.cu)
oblinfer_internal_includes(oblinfer-hop)
oblinfer_cuda_target(oblinfer-hop)
target_link_libraries(oblinfer-hop PRIVATE CUDA::cudart)
