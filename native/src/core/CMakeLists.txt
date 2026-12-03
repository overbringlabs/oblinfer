# Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for oblinfer.
add_library(oblinfer_core STATIC
  arena.cu
  decode_graph.cpp
  device.cu
  dtype.cpp
  gguf.cpp
  host_memory.cpp
  safetensors.cpp
  tensor.cpp
)
oblinfer_cuda_target(oblinfer_core)
oblinfer_internal_includes(oblinfer_core)
target_include_directories(oblinfer_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(oblinfer_core PUBLIC
  CUDA::cudart CUDA::nvtx3 Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json)
