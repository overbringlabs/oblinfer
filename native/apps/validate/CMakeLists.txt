add_executable(oblinfer-validate main.cpp)
ingine_internal_includes(oblinfer-validate)
target_compile_definitions(oblinfer-validate PRIVATE INGINE_REPO_DIR="${PROJECT_SOURCE_DIR}/..")
target_link_libraries(oblinfer-validate PRIVATE ingine_model nlohmann_json::nlohmann_json)
