# lfm3: header-only at scaffold stage. The INTERFACE target carries the pack's include root and the
# constants header; the name classifier and inventory checker are host-only objects compiled on every
# build so they cannot rot. Nothing here links into ingine-serve unless INGINE_ARCH_PACK=lfm3.
add_library(lfm3_data INTERFACE)
target_include_directories(lfm3_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(lfm3_data INTERFACE model/model_data.h)

add_library(lfm3_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(lfm3_data_check PRIVATE lfm3_data)

# GGUF name grammar + whole-file inventory checker. Host-only: no CUDA, no core/ headers; the
# model_lfm3_* tests link it (and ingine_core in the data-check test for the real-file pass).
add_library(lfm3_names OBJECT model/tensor_names.cpp)
target_include_directories(lfm3_names PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfm3_names PRIVATE lfm3_data)
