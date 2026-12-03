# oblinfer-bench: end-to-end prefill/decode/speculative speed (port of engine/bench/bench_e2e.py). Needs the model.
if(TARGET ingine_model)
  add_executable(oblinfer-bench main.cpp forced.cpp)
  ingine_internal_includes(oblinfer-bench)
  target_compile_definitions(oblinfer-bench PRIVATE INGINE_REPO_DIR="${PROJECT_SOURCE_DIR}/..")
  target_link_libraries(oblinfer-bench PRIVATE ingine_model ingine_serve ingine_text ingine_utf8proc CUDA::cudart)
else()
  message(STATUS "oblinfer-bench: ingine_model not in this tree; skipped")
endif()
