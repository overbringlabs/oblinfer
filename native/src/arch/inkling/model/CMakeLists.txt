add_library(oblinfer_model STATIC
  weights.cpp
  state.cpp
  decoder.cpp
  runtime.cpp
  generator.cpp
  model_kernels.cu
)
# prefill (package Prefill) and the speculative loop (package Spec)
foreach(src prefill.cpp drafter.cpp spec.cpp)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${src})
    target_sources(oblinfer_model PRIVATE ${src})
  endif()
endforeach()
oblinfer_cuda_target(oblinfer_model)
oblinfer_internal_includes(oblinfer_model)
target_include_directories(oblinfer_model PUBLIC
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/arch/inkling ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(oblinfer_model PUBLIC
  oblinfer_core
  oblinfer_kernels_dense
  oblinfer_kernels_moe
  oblinfer_kernels_attn
  oblinfer_kernels_head
  nlohmann_json::nlohmann_json
  CUDA::cudart)
foreach(area prefill draft seal)
  if(TARGET oblinfer_kernels_${area})
    target_link_libraries(oblinfer_model PUBLIC oblinfer_kernels_${area})
  endif()
endforeach()
# the vision tower (image input); its matrix products use the prefill GEMM
if(TARGET oblinfer_kernels_vision AND TARGET oblinfer_kernels_prefill AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/vision.cpp)
  target_sources(oblinfer_model PRIVATE vision.cpp)
  target_link_libraries(oblinfer_model PUBLIC oblinfer_kernels_vision)
endif()
