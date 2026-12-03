# oblinfer-bench: end-to-end prefill/decode/speculative speed (port of engine/bench/bench_e2e.py). Needs the model.
if(TARGET oblinfer_model)
  add_executable(oblinfer-bench main.cpp forced.cpp)
  oblinfer_internal_includes(oblinfer-bench)
  target_compile_definitions(oblinfer-bench PRIVATE OBLINFER_REPO_DIR="${PROJECT_SOURCE_DIR}/..")
  target_link_libraries(oblinfer-bench PRIVATE oblinfer_model oblinfer_serve oblinfer_text oblinfer_utf8proc CUDA::cudart)
else()
  message(STATUS "oblinfer-bench: oblinfer_model not in this tree; skipped")
endif()
