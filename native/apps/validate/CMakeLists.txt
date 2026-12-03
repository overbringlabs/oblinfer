add_executable(oblinfer-validate main.cpp)
oblinfer_internal_includes(oblinfer-validate)
target_compile_definitions(oblinfer-validate PRIVATE OBLINFER_REPO_DIR="${PROJECT_SOURCE_DIR}/..")
target_link_libraries(oblinfer-validate PRIVATE oblinfer_model nlohmann_json::nlohmann_json)
